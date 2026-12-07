"""Подготовка наборов данных и батчей FractalNet."""

import hashlib
import json
import random
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CIFAR_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
CIFAR_LABELS = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def write_json(path, value):
    """Записывает результат целиком, даже если процесс остановится при записи."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def scan_photo(path):
    # Декодируем изображение до конца и хешируем пиксели с учётом EXIF.
    # Так одинаковые кадры с разными именами или метаданными попадут в одну группу.
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        fingerprint = hashlib.sha256(f"{image.width}x{image.height}:".encode())
        fingerprint.update(image.tobytes())
        return fingerprint.hexdigest()


def stratified_counts(groups, fraction):
    # Метод наибольших остатков сохраняет нужный общий размер выборки.
    sizes = {label: len(items) for label, items in groups.items()}
    quotas = {label: size * fraction for label, size in sizes.items()}
    counts = {label: int(quota) for label, quota in quotas.items()}
    remainder = round(sum(sizes.values()) * fraction) - sum(counts.values())
    order = sorted(quotas, key=lambda label: (-(quotas[label] - counts[label]), label))
    for label in order[:remainder]:
        counts[label] += 1
    return counts


def prepare_dogs(root, destination, seed):
    image_root = root / "images" / "Images"
    if not image_root.is_dir():
        raise FileNotFoundError(f"Не найден каталог {image_root}")
    paths = sorted(path for path in image_root.glob("*/*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    breeds = sorted({path.parent.name for path in paths})
    if len(breeds) != 120:
        raise ValueError(f"Ожидалось 120 каталогов пород, найдено {len(breeds)}")
    by_content = defaultdict(list)
    invalid = []

    def inspect(path):
        relative = path.relative_to(root).as_posix()
        try:
            return (relative, path.parent.name, scan_photo(path)), None
        except (OSError, ValueError) as error:
            return None, {"image": relative, "error": str(error)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        for photo, error in pool.map(inspect, paths):
            if error:
                invalid.append(error)
            else:
                relative, breed, key = photo
                by_content[key].append((relative, breed))

    groups = {breed: [] for breed in breeds}
    duplicates = []
    for key, items in by_content.items():
        labels = {breed for _, breed in items}
        # При конфликте меток исключаем всю группу. В остальных оставляем один файл.
        keep = items[0] if len(labels) == 1 else None
        if len(items) > 1:
            duplicates.append({"kept": keep[0] if keep else None, "images": [item[0] for item in items]})
        if keep:
            relative, breed = keep
            groups[breed].append({"image": relative, "breed": breed, "sha256_rgb": key})

    eval_counts = stratified_counts(groups, 0.30)
    # Две отложенные доли отличаются максимум на один файл для каждой породы.
    target_val = (sum(eval_counts.values()) + 1) // 2
    val_counts = {breed: count // 2 for breed, count in eval_counts.items()}
    odd = [breed for breed, count in eval_counts.items() if count % 2]
    for breed in odd[:target_val - sum(val_counts.values())]:
        val_counts[breed] += 1
    rng = random.Random(seed)
    splits = {name: [] for name in ("train", "val", "test")}
    for breed, photos in groups.items():
        rng.shuffle(photos)
        val_count, eval_count = val_counts[breed], eval_counts[breed]
        if min(val_count, eval_count - val_count, len(photos) - eval_count) < 1:
            raise ValueError(f"Недостаточно проверенных изображений породы {breed}")
        splits["val"].extend(photos[:val_count])
        splits["test"].extend(photos[val_count:eval_count])
        splits["train"].extend(photos[eval_count:])
    for photos in splits.values():
        rng.shuffle(photos)
    hashes = [{row["sha256_rgb"] for row in rows} for rows in splits.values()]
    if sum(map(len, hashes)) != len(set.union(*hashes)):
        raise RuntimeError("Нарушена непересекаемость выборок")
    metadata = {
        "seed": seed,
        "raw_images": len(paths),
        "invalid_images": invalid,
        "duplicate_groups": duplicates,
        "classes": breeds,
        "counts": {name: len(rows) for name, rows in splits.items()},
        "class_counts": {name: dict(sorted(Counter(row["breed"] for row in rows).items()))
                         for name, rows in splits.items()},
        "splits": splits,
    }
    write_json(destination, metadata)
    print(f"Stanford Dogs: {metadata['counts']}, повреждённых: {len(invalid)}, "
          f"групп дублей: {len(duplicates)}", flush=True)


def read_cifar(path):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "md5").hexdigest()
    if digest != CIFAR_MD5:
        raise ValueError(f"Контрольная сумма CIFAR-10 не совпала: {digest}")
    with tarfile.open(path, "r:gz") as archive:
        def read(name):
            # Читаем только известные записи из архива, без распаковки на диск.
            with archive.extractfile(f"cifar-10-batches-bin/{name}.bin") as file:
                records = np.frombuffer(file.read(), dtype=np.uint8).reshape(10_000, 3073)
            return records

        train = np.concatenate([read(f"data_batch_{i}") for i in range(1, 6)])
        test = read("test_batch")
    return train, test


def unpack_cifar(records):
    pixels = records[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(pixels), records[:, 0].astype(np.int64)


def load_cifar(path, seed):
    train, test = read_cifar(path)
    rng = np.random.default_rng(seed)
    # Берём 500 примеров каждого класса из официального train для валидации.
    subsets = [rng.permutation(np.flatnonzero(train[:, 0] == label)) for label in range(10)]
    val_ids = np.concatenate([ids[:500] for ids in subsets])
    train_ids = np.concatenate([ids[500:] for ids in subsets])
    return unpack_cifar(train[train_ids]), unpack_cifar(train[val_ids]), unpack_cifar(test)


def load_dogs(root, manifest, split, size):
    rows = manifest["splits"][split]
    class_index = {name: i for i, name in enumerate(manifest["classes"])}

    def read(row):
        with Image.open(root / row["image"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            return np.asarray(ImageOps.pad(image, (size, size), Image.Resampling.BILINEAR,
                                           color=(128, 128, 128)))

    with ThreadPoolExecutor(max_workers=8) as pool:
        pixels = np.stack(list(pool.map(read, rows)))
    return pixels, np.asarray([class_index[row["breed"]] for row in rows], dtype=np.int64)


class Batches:
    """Хранит изображения в uint8, готовит батчи на устройстве обучения."""

    def __init__(self, data, batch_size, device, mean, std, augmentation=None):
        import torch

        pixels, labels = data
        self.pixels = torch.from_numpy(pixels).to(device)
        self.labels = torch.from_numpy(labels).to(device)
        self.batch_size = batch_size
        self.device = device
        self.mean = torch.tensor(mean, device=device)
        self.std = torch.tensor(std, device=device)
        self.augmentation = augmentation

    def iterate(self, seed):
        import torch

        generator = torch.Generator(device=self.device).manual_seed(seed)
        order = torch.arange(len(self.labels), device=self.device)
        if self.augmentation:
            order = torch.randperm(len(self.labels), generator=generator, device=self.device)
        for ids in order.split(self.batch_size):
            images = self.pixels[ids]
            if self.augmentation:
                count, height, width, _ = images.shape
                flip = torch.rand((count, 1, 1, 1), generator=generator, device=self.device) < 0.5
                images = torch.where(flip, images.flip((2,)), images)
                if self.augmentation == "cifar":
                    # Отражающее дополнение и отдельный сдвиг для каждого изображения.
                    coordinates = torch.arange(height, device=self.device)
                    shifts = torch.randint(-4, 5, (count, 2, 1), generator=generator, device=self.device)
                    xy = coordinates + shifts
                    xy = torch.minimum(xy.abs(), 2 * (width - 1) - xy)
                    images = images[torch.arange(count, device=self.device)[:, None, None],
                                    xy[:, 0, :, None], xy[:, 1, None, :]]
                else:
                    brightness = torch.rand((count, 1, 1, 1), generator=generator, device=self.device)
                    images = (images.float() * (0.9 + 0.2 * brightness)).clamp_(0, 255)
            images = images.float().div_(255).sub_(self.mean).div_(self.std)
            yield images.permute(0, 3, 1, 2), self.labels[ids]
