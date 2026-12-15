"""Подготовка данных, обучение FractalNet и примеры классификации Stanford Dogs."""

import argparse
import hashlib
import json
import math
import platform
import random
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from data_pipeline import Batches, CIFAR_LABELS, load_cifar, load_dogs, prepare_dogs, write_json
from model import CHANNELS, DROPOUT, FractalNet
from optimizers import AdaSmoothDelta

PROJECT = Path(__file__).resolve().parent
SEED = 42
DOG_SIZE = 64
CIFAR_SIZE = 32
ADAM_RATES = (0.0003, 0.001)
DELTA_RATES = (0.1, 0.5)


def new_model(classes, device):
    random.seed(SEED)
    torch.manual_seed(SEED)
    return FractalNet(classes).to(device=device, memory_format=torch.channels_last)


def platform_info(device, amp):
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "precision": "BF16 AMP" if amp else "FP32",
    }


def epoch_pass(model, batches, device, amp, seed, optimizer=None, classes=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.int64, device=device)
    confusion = torch.zeros(classes * classes, dtype=torch.int64, device=device) if classes else None
    count = 0
    started = perf_counter()
    with torch.set_grad_enabled(training):
        for images, labels in batches.iterate(seed):
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            prediction = logits.detach().argmax(1)
            size = len(labels)
            loss_sum += loss.detach() * size
            correct += (prediction == labels).sum()
            count += size
            if confusion is not None:
                # Строка матрицы — истинный класс, столбец — предсказанный.
                index = labels * classes + prediction
                confusion.scatter_add_(0, index, torch.ones_like(index))
    result = {
        "loss": float(loss_sum) / count,
        "accuracy": int(correct) / count,
        "images": count,
        "seconds": perf_counter() - started,
    }
    if confusion is not None:
        table = confusion.reshape(classes, classes)
        true_positive = table.diag()
        recall = true_positive / table.sum(1).clamp_min(1)
        precision = true_positive / table.sum(0).clamp_min(1)
        result.update(
            precision_macro=float(precision.double().mean()),
            recall_macro=float(recall.double().mean()),
            precision_per_class=precision.tolist(),
            recall_per_class=recall.tolist(),
            confusion_matrix=table.tolist(),
        )
    return result


def save_checkpoint(path, model, record, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pt.tmp")
    torch.save({"model_state_dict": model.state_dict(), "epoch": record["epoch"],
                "validation_accuracy": record["val"]["accuracy"], **metadata}, temp)
    temp.replace(path)


def config(device, amp, args, image_size, mean, std, classes, epochs, rates):
    return {
        "environment": platform_info(device, amp),
        "seed": SEED,
        "batch_size": args.batch_size,
        "epochs": epochs,
        "input_size": image_size,
        "classes": classes,
        "channels": list(CHANNELS),
        "columns": 3,
        "dropout": list(DROPOUT),
        "global_drop_probability": 0.5,
        "local_drop_probability": 0.15,
        "normalization": {"mean": mean, "std": std},
        "loss": "CrossEntropyLoss",
        "scheduler": "CosineAnnealingLR",
        "learning_rates": rates,
        "checkpoint_selection": "max validation accuracy, earliest on ties",
    }


def trial(model, train, val, name, rate, epochs, device, amp, folder, metadata):
    if name == "AdaSmoothDelta":
        optimizer = AdaSmoothDelta(model.parameters(), lr=rate)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=rate, fused=device.type == "cuda")
    # У пилотов постоянный LR. В основных запусках одинаковый по форме scheduler.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs) if folder else None
    history = []
    best = None
    for epoch in range(1, epochs + 1):
        seed = SEED + epoch
        random.seed(seed)
        torch.manual_seed(seed)
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train": epoch_pass(model, train, device, amp, seed, optimizer),
            "val": epoch_pass(model, val, device, amp, seed),
        }
        if not math.isfinite(row["train"]["loss"]) or not math.isfinite(row["val"]["loss"]):
            raise FloatingPointError(f"{name}, lr={rate}, эпоха {epoch}: нечисловая loss")
        history.append(row)
        if best is None or row["val"]["accuracy"] > best["val"]["accuracy"]:
            best = row
            if folder:
                save_checkpoint(folder / "best.pt", model, row, metadata)
        if folder:
            write_json(folder / "history.json", history)
            scheduler.step()
        print(f"{folder.name if folder else 'pilot'} | {name} lr={rate:g} | {epoch}/{epochs} | "
              f"train {row['train']['accuracy']:.2%} | val {row['val']['accuracy']:.2%} | "
              f"val loss {row['val']['loss']:.4f} | {row['train']['seconds']:.1f} с", flush=True)
    return best


def cifar_experiment(args, device, amp):
    folder = args.output
    train_data, val_data, test_data = load_cifar(args.cifar, SEED)
    # Статистики считаем только по CIFAR train и затем используем во всех запусках.
    pixels = train_data[0].reshape(-1, 3)
    mean = (pixels.mean(0) / 255).tolist()
    std = (pixels.std(0) / 255).tolist()
    train = Batches(train_data, args.batch_size, device, mean, std, "cifar")
    val = Batches(val_data, args.batch_size, device, mean, std)
    lr = 0.001
    settings = config(device, amp, args, CIFAR_SIZE, mean, std, CIFAR_LABELS, args.epochs, {"Adam": lr})
    model = new_model(10, device)
    settings["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    settings["split_counts"] = {"train": len(train_data[1]), "val": len(val_data[1]), "test": len(test_data[1])}
    write_json(folder / "config.json", settings)
    best = trial(model, train, val, "Adam", lr, args.epochs, device, amp, folder,
                 {"classes": CIFAR_LABELS, "normalization": settings["normalization"]})
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True, map_location=device)["model_state_dict"])
    test = Batches(test_data, args.batch_size, device, mean, std)
    report = epoch_pass(model, test, device, amp, SEED, classes=10)
    report["best_epoch"] = best["epoch"]
    write_json(folder / "test.json", report)
    print(f"CIFAR-10 test accuracy: {report['accuracy']:.2%}", flush=True)


def dog_experiments(args, device, amp):
    folder = args.output
    manifest = json.loads(args.splits.read_text(encoding="utf-8"))
    classes = manifest["classes"]
    source = torch.load(args.pretrained, weights_only=True, map_location="cpu")
    if source["classes"] != CIFAR_LABELS:
        raise ValueError("Ожидался чекпоинт FractalNet на CIFAR-10")
    mean, std = (source["normalization"][name] for name in ("mean", "std"))
    print("Подготовка Stanford Dogs train и val", flush=True)
    train = Batches(load_dogs(args.archive, manifest, "train", DOG_SIZE),
                    args.batch_size, device, mean, std, "dogs")
    val = Batches(load_dogs(args.archive, manifest, "val", DOG_SIZE),
                  args.batch_size, device, mean, std)

    def initialize(transfer):
        model = new_model(len(classes), device)
        if transfer:
            # Загружаем все свёртки и BatchNorm. Новый слой на 120 классов уже создан.
            backbone = {name: tensor for name, tensor in source["model_state_dict"].items()
                        if not name.startswith("classifier.")}
            missing, unexpected = model.load_state_dict(backbone, strict=False)
            if set(missing) != {"classifier.weight", "classifier.bias"} or unexpected:
                raise ValueError("Чекпоинт не соответствует конфигурации FractalNet")
        return model

    settings = config(device, amp, args, DOG_SIZE, mean, std, classes, args.epochs,
                      {"Adam": ADAM_RATES, "AdaSmoothDelta": DELTA_RATES})
    with args.pretrained.open("rb") as file:
        pretrained_hash = hashlib.file_digest(file, "sha256").hexdigest()
    settings.update(
        pilot_epochs=args.pilot_epochs,
        split_counts=manifest["counts"],
        split_sha256=hashlib.sha256(args.splits.read_bytes()).hexdigest(),
        pretrained_epoch=source["epoch"],
        pretrained_sha256=pretrained_hash,
        parameters=sum(parameter.numel() for parameter in initialize(False).parameters()),
    )
    write_json(folder / "config.json", settings)
    pilots = {}
    rates = {}
    for name, candidates in (("Adam", ADAM_RATES), ("AdaSmoothDelta", DELTA_RATES)):
        pilots[name] = []
        for rate in candidates:
            try:
                best = trial(initialize(True), train, val, name, rate, args.pilot_epochs,
                             device, amp, None, {})
                pilots[name].append({"lr": rate, "best_val_accuracy": best["val"]["accuracy"],
                                     "epoch": best["epoch"]})
            except FloatingPointError as error:
                pilots[name].append({"lr": rate, "error": str(error)})
                print(error, flush=True)
        valid = [item for item in pilots[name] if "best_val_accuracy" in item]
        if not valid:
            raise RuntimeError(f"Все пробные запуски {name} завершились с ошибкой")
        rates[name] = max(valid, key=lambda item: item["best_val_accuracy"])["lr"]
        write_json(folder / "pilots.json", pilots)
    settings["selected_lr"] = rates
    write_json(folder / "config.json", settings)

    experiments = (
        ("transfer_adam", "Adam", True),
        ("transfer_adasmoothdelta", "AdaSmoothDelta", True),
        ("scratch_adam", "Adam", False),
    )
    for key, name, transfer in experiments:
        trial(initialize(transfer), train, val, name, rates[name], args.epochs, device, amp,
              folder / key, {"classes": classes, "normalization": settings["normalization"],
                             "optimizer": name, "lr": rates[name], "pretrained": transfer})

    # Тестовая выборка читается после обучения и отбора всех трёх моделей.
    print("Итоговая оценка на Stanford Dogs test", flush=True)
    test = Batches(load_dogs(args.archive, manifest, "test", DOG_SIZE),
                   args.batch_size, device, mean, std)
    results = {}
    for key, _, _ in experiments:
        model = initialize(False)
        checkpoint = torch.load(folder / key / "best.pt", weights_only=True, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        report = epoch_pass(model, test, device, amp, SEED, classes=len(classes))
        report.update(best_epoch=checkpoint["epoch"], best_val_accuracy=checkpoint["validation_accuracy"])
        write_json(folder / key / "test.json", report)
        results[key] = {name: val for name, val in report.items()
                        if name not in ("precision_per_class", "recall_per_class", "confusion_matrix")}
        print(f"{key} | accuracy {report['accuracy']:.2%} | precision macro {report['precision_macro']:.2%} | "
              f"recall macro {report['recall_macro']:.2%}", flush=True)
    write_json(folder / "summary.json", results)


def dog_examples(args, device, amp):
    from report import classification_examples

    manifest = json.loads(args.splits.read_text(encoding="utf-8"))
    classes = manifest["classes"]
    rows = manifest["splits"]["test"]
    if not rows:
        raise ValueError("Тестовая выборка Stanford Dogs пуста")
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if checkpoint["classes"] != classes:
        raise ValueError("Порядок пород в чекпоинте не совпадает с файлом разбиения")

    model = new_model(len(classes), device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    normalization = checkpoint["normalization"]
    batches = Batches(load_dogs(args.archive, manifest, "test", DOG_SIZE), args.batch_size,
                      device, normalization["mean"], normalization["std"])

    correct, incorrect = [], []
    # Без аугментации Batches сохраняет порядок записей из разбиения.
    test_rows = iter(rows)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        for images, _ in batches.iterate(SEED):
            for index in model(images).argmax(1).tolist():
                row = next(test_rows)
                breed = classes[index]
                group = correct if row["breed"] == breed else incorrect
                if len(group) < args.count:
                    group.append((row["image"], row["breed"], breed))
            if len(correct) == len(incorrect) == args.count:
                break

    training = "дообучение" if checkpoint["pretrained"] else "обучение с нуля"
    title = f"FractalNet на Stanford Dogs · {training} + {checkpoint['optimizer']}"
    output = args.output or args.checkpoint.with_name("examples.png")
    classification_examples(args.archive, (correct, incorrect), output, title)
    print(f"{output} | верных примеров: {len(correct)} | ошибок: {len(incorrect)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="проверить фотографии и построить разбиение")
    prepare.add_argument("--archive", type=Path, default=PROJECT.parent / "archive")
    prepare.add_argument("--splits", type=Path, default=PROJECT / "runs" / "dogs_splits.json")
    cifar = commands.add_parser("pretrain", help="обучить FractalNet на CIFAR-10")
    cifar.add_argument("--cifar", type=Path, default=PROJECT / "data" / "cifar-10-binary.tar.gz")
    dogs = commands.add_parser("dogs", help="провести три эксперимента на Stanford Dogs")
    dogs.add_argument("--archive", type=Path, default=PROJECT.parent / "archive")
    dogs.add_argument("--splits", type=Path, default=PROJECT / "runs" / "dogs_splits.json")
    dogs.add_argument("--pretrained", type=Path, default=PROJECT / "runs" / "cifar10" / "best.pt")
    dogs.add_argument("--pilot-epochs", type=int, default=2)
    examples = commands.add_parser("examples", help="сохранить коллаж предсказаний на тестовых фото")
    examples.add_argument("--archive", type=Path, default=PROJECT.parent / "archive")
    examples.add_argument("--splits", type=Path, default=PROJECT / "runs" / "dogs_splits.json")
    examples.add_argument("--checkpoint", type=Path,
                          default=PROJECT / "runs" / "dogs" / "transfer_adam" / "best.pt")
    examples.add_argument("--output", type=Path, help="PNG; по умолчанию examples.png рядом с весами")
    examples.add_argument("--count", type=int, default=5, help="число примеров в каждом ряду")
    examples.add_argument("--batch-size", type=int, default=128)
    examples.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    for command, output, epochs in ((cifar, "cifar10", 48), (dogs, "dogs", 48)):
        command.add_argument("--output", type=Path, default=PROJECT / "runs" / output)
        command.add_argument("--epochs", type=int, default=epochs)
        command.add_argument("--batch-size", type=int, default=128)
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_dogs(args.archive.resolve(), args.splits, SEED)
        return
    if args.command == "examples":
        if min(args.count, args.batch_size) < 1:
            examples.error("Число примеров и размер батча должны быть положительными")
        for path in (args.splits, args.checkpoint):
            if not path.is_file():
                examples.error(f"Не найден файл {path}")
    else:
        if min(args.epochs, args.batch_size, getattr(args, "pilot_epochs", 1)) < 1:
            parser.error("Число эпох и размер батча должны быть положительными")
        if args.output.exists() and any(args.output.iterdir()):
            parser.error("Каталог результатов занят, укажите другой --output")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA недоступна. Проверьте драйвер и сборку PyTorch или укажите --device cpu")
    device = torch.device(args.device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(platform_info(device, amp), flush=True)
    runs = {"pretrain": cifar_experiment, "dogs": dog_experiments, "examples": dog_examples}
    runs[args.command](args, device, amp)


if __name__ == "__main__":
    main()
