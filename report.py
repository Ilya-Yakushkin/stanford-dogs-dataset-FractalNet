"""Строит графики, CSV-таблицы и итоговый раздел README из сохранённых метрик."""

import argparse
import csv
import json
import os
from pathlib import Path
from textwrap import fill

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).parent / "data" / "mpl-cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

PROJECT = Path(__file__).resolve().parent
EXPERIMENTS = {
    "transfer_adam": "Дообучение + Adam",
    "transfer_adasmoothdelta": "Дообучение + AdaSmoothDelta",
    "scratch_adam": "С нуля + Adam",
}
COLORS = ("#245aa4", "#bc6426", "#258073")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def learning_curves(histories, file, title):
    figure, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained", sharex=True)
    figure.suptitle(title, fontweight="bold")
    for (name, history), color in zip(histories.items(), COLORS):
        epochs = [row["epoch"] for row in history]
        for i, split in enumerate(("train", "val")):
            for j, metric in enumerate(("loss", "accuracy")):
                multiplier = 100 if metric == "accuracy" else 1
                axis = axes[i, j]
                axis.plot(epochs, [row[split][metric] * multiplier for row in history],
                          color=color, linewidth=1.8, label=name)
                axis.grid(alpha=0.25)
                axis.set_title(f"{split} · {'Accuracy, %' if j else 'Cross-entropy'}")
                if i:
                    axis.set_xlabel("Эпоха")
    axes[0, 0].legend(fontsize=8, loc="best")
    figure.savefig(file)
    plt.close(figure)


def confusion_artifacts(classes, result, folder, title):
    matrix = np.asarray(result["confusion_matrix"], dtype=np.int64)
    with (folder / "confusion.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["actual/predicted", *classes])
        writer.writerows([name, *row] for name, row in zip(classes, matrix))
    with (folder / "per_class.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "class", "support", "precision", "recall"])
        writer.writerows(zip(range(len(classes)), classes, matrix.sum(1),
                             result["precision_per_class"], result["recall_per_class"]))

    # Нормируем каждую строку по числу реальных объектов этой породы.
    normalized = matrix / matrix.sum(1, keepdims=True).clip(min=1)
    figure, axis = plt.subplots(figsize=(7.5, 6.5), layout="constrained")
    heatmap = axis.imshow(normalized * 100, vmin=0, vmax=100, cmap="Blues", interpolation="nearest")
    marks = list(range(0, len(classes), 10))
    axis.set_xticks(marks)
    axis.set_yticks(marks)
    axis.set(xlabel="Предсказанный класс", ylabel="Истинный класс", title=title)
    figure.colorbar(heatmap, ax=axis, label="% изображений истинного класса")
    figure.savefig(folder / "confusion.png", dpi=165)
    plt.close(figure)


def classification_examples(root, examples, file, title):
    columns = max(1, *map(len, examples))
    figure, grid = plt.subplots(2, columns, squeeze=False, layout="constrained",
                                figsize=(max(8, 3.0 * columns), 6.5))
    figure.suptitle(title, fontweight="bold")
    try:
        for axes, samples, status, color in zip(
            grid, examples, ("Верно", "Ошибка"), ("#24643d", "#a42c2c")
        ):
            for axis in axes:
                axis.set_axis_off()
            if not samples:
                axes[0].text(0.5, 0.5, f"{status}\nНет примеров", ha="center", va="center")
            for axis, (path, actual, predicted) in zip(axes, samples):
                with Image.open(root / path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    image.thumbnail((640, 640), Image.Resampling.LANCZOS)
                    axis.imshow(image)
                actual = actual.split("-", 1)[-1].replace("_", " ")
                predicted = predicted.split("-", 1)[-1].replace("_", " ")
                axis.set_title(status + "\n" + fill(f"Истинная: {actual}", 35) + "\n"
                               + fill(f"Предсказано: {predicted}", 35), fontsize=9, color=color)
        file.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(file, dpi=165)
    finally:
        plt.close(figure)


def make_summary(output, cifar, dogs, manifest, relative):
    results = read(dogs / "summary.json")
    settings = read(dogs / "config.json")
    pretraining = read(cifar / "config.json")
    pretest = read(cifar / "test.json")
    counts = manifest["counts"]
    lines = [
        "## Параметры выполненных запусков",
        "",
        f"- Среда — {settings['environment']['os']}, Python {settings['environment']['python']}, "
        f"PyTorch {settings['environment']['torch']}, {settings['environment']['device']}, "
        f"{settings['environment']['precision']}.",
        f"- Stanford Dogs — {manifest['raw_images']} исходных файлов, "
        f"{len(manifest['invalid_images'])} нечитаемых, {len(manifest['duplicate_groups'])} групп дублей. "
        f"После проверки train — {counts['train']}, val — {counts['val']}, test — {counts['test']}.",
        f"- CIFAR-10 — вход {pretraining['input_size']}×{pretraining['input_size']}, "
        f"батч {pretraining['batch_size']}, {pretraining['epochs']} эпох, "
        f"Adam с начальным LR {pretraining['learning_rates']['Adam']:g}, "
        f"CosineAnnealingLR. Лучшая эпоха {pretest['best_epoch']}, "
        f"accuracy на официальном тесте {pretest['accuracy']:.2%}.",
        f"- Stanford Dogs — вход {settings['input_size']}×{settings['input_size']}, "
        f"батч {settings['batch_size']}, {settings['epochs']} эпох, CrossEntropyLoss, "
        f"CosineAnnealingLR, seed {settings['seed']}, {settings['parameters']:,} параметров.",
        f"- Подбор LR — {settings['pilot_epochs']} эпох на кандидата. "
        "Пилотные запуски используют постоянный LR. Кандидат выбран по максимальной accuracy на val. "
        "Оба запуска Adam используют одинаковый начальный LR.",
        "",
        "## Итог на отложенной выборке Stanford Dogs",
        "",
        "| Запуск | Начальный LR | Лучшая эпоха | Val accuracy | Test accuracy | Precision macro | Recall macro |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, label in EXPERIMENTS.items():
        result = results[name]
        optimizer = "AdaSmoothDelta" if name.endswith("adasmoothdelta") else "Adam"
        lines.append(
            f"| {label} | {settings['selected_lr'][optimizer]:g} | {result['best_epoch']} | "
            f"{result['best_val_accuracy']:.2%} | {result['accuracy']:.2%} | "
            f"{result['precision_macro']:.2%} | {result['recall_macro']:.2%} |"
        )
    difference = 100 * (results["transfer_adam"]["recall_macro"] - results["scratch_adam"]["recall_macro"])
    delta = 100 * (results["transfer_adasmoothdelta"]["recall_macro"]
                   - results["transfer_adam"]["recall_macro"])
    best_recall = max(results, key=lambda key: results[key]["recall_macro"])
    best_precision = max(results, key=lambda key: results[key]["precision_macro"])
    scratch_matrix = np.asarray(read(dogs / "scratch_adam" / "test.json")["confusion_matrix"])
    scratch_coverage = np.count_nonzero(scratch_matrix.sum(0))
    lines.extend([
        "",
        f"![Обучение на CIFAR-10]({relative(cifar / 'learning_curves.svg')})",
        "",
        f"![Сравнение кривых на Stanford Dogs]({relative(dogs / 'learning_curves.svg')})",
        "",
        "Для каждого запуска доступны попородные метрики и матрица ошибок. "
        "В CSV приведены абсолютные количества, на рисунке — проценты внутри истинного класса.",
        "",
    ])
    for name, label in EXPERIMENTS.items():
        folder = dogs / name
        lines.append(f"- {label}. [Метрики по породам]({relative(folder / 'per_class.csv')}), "
                     f"[матрица]({relative(folder / 'confusion.png')}), "
                     f"[матрица CSV]({relative(folder / 'confusion.csv')}).")
    lines.extend([
        "",
        "## Выводы",
        "",
        f"- При переходе от случайной инициализации к предобучению с Adam macro Recall изменился "
        f"на **{difference:+.2f} п.п.**, а macro Precision — на "
        f"**{100 * (results['transfer_adam']['precision_macro'] - results['scratch_adam']['precision_macro']):+.2f} п.п.**",
        f"- При одинаковых начальных весах разница AdaSmoothDelta относительно Adam "
        f"составила **{delta:+.2f} п.п.** по macro Recall и "
        f"**{100 * (results['transfer_adasmoothdelta']['precision_macro'] - results['transfer_adam']['precision_macro']):+.2f} п.п.** "
        "по macro Precision.",
        f"- Максимальный macro Recall в этой серии у запуска «{EXPERIMENTS[best_recall]}», "
        f"максимальный macro Precision у запуска «{EXPERIMENTS[best_precision]}».",
        f"- Модель с нуля предсказала только {scratch_coverage} из {len(manifest['classes'])} пород "
        "хотя бы один раз. Нулевая полнота по остальным породам снизила среднее по классам.",
        "- Сравнение относится к одному разбиению, одному seed, выбранной сетке LR и фиксированному числу эпох. "
        "Вход 64×64 ограничивает детализацию мелких признаков пород. CIFAR-10 передаёт общие визуальные "
        "признаки, а классы пород изучаются отдельно на Stanford Dogs.",
    ])
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cifar", type=Path, default=PROJECT / "runs" / "cifar10")
    parser.add_argument("--dogs", type=Path, default=PROJECT / "runs" / "dogs")
    parser.add_argument("--splits", type=Path, default=PROJECT / "runs" / "dogs_splits.json")
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args()
    cifar, dogs = args.cifar.resolve(), args.dogs.resolve()
    histories = {label: read(dogs / name / "history.json") for name, label in EXPERIMENTS.items()}
    learning_curves({"Предобучение + Adam": read(cifar / "history.json")},
                    cifar / "learning_curves.svg", "FractalNet на CIFAR-10")
    learning_curves(histories, dogs / "learning_curves.svg", "FractalNet на Stanford Dogs")
    manifest = read(args.splits)
    for name, label in EXPERIMENTS.items():
        folder = dogs / name
        confusion_artifacts(manifest["classes"], read(folder / "test.json"), folder, label)

    summary = dogs / "results.md"
    make_summary(summary, cifar, dogs, manifest,
                 lambda path: Path(os.path.relpath(path, dogs)).as_posix())
    if args.update_readme:
        begin, end = "<!-- results:start -->", "<!-- results:end -->"
        readme = PROJECT / "README.md"
        before, _, tail = readme.read_text(encoding="utf-8").partition(begin)
        _, found, after = tail.partition(end)
        if not found:
            raise RuntimeError("В README отсутствуют границы раздела результатов")
        generated = dogs / "readme_results.tmp"
        make_summary(generated, cifar, dogs, manifest,
                     lambda path: Path(os.path.relpath(path, PROJECT)).as_posix())
        readme.write_text(before + begin + "\n\n" + generated.read_text(encoding="utf-8")
                          + "\n" + end + after, encoding="utf-8")
        generated.unlink()


if __name__ == "__main__":
    main()
