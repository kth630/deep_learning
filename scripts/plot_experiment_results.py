# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=1.26"]
# ///

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_LOSS = 1.0
CLASSES = tuple(range(18))
OPTIMIZER_COLORS = {
    "SGD": "#2866a4",
    "Momentum": "#087e65",
    "AdaGrad": "#b55424",
}


@dataclass(frozen=True)
class History:
    epochs: np.ndarray
    train_loss: np.ndarray
    val_accuracy: np.ndarray
    cumulative_time: np.ndarray
    test_accuracy: float


def read_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: no data rows")
    return rows


def read_histories(path, *, comparison=False):
    required = ["lr", "epoch", "train_loss", "val_accuracy", "training_time", "test_accuracy"]
    if comparison:
        required.append("cumulative_time")
    grouped = defaultdict(list)
    for row in read_rows(path, required):
        rate = float(row["lr"])
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError(f"{path}: invalid learning rate {rate}")
        grouped[rate].append(row)

    histories = {}
    for rate, rows in sorted(grouped.items()):
        rows.sort(key=lambda row: int(row["epoch"]))
        epochs = np.array([int(row["epoch"]) for row in rows])
        if not np.array_equal(epochs, np.arange(1, len(rows) + 1)):
            raise ValueError(f"{path}: missing or duplicate epochs for lr={rate:g}")
        if not rows[-1]["test_accuracy"].strip():
            raise ValueError(f"{path}: missing final test accuracy for lr={rate:g}")
        loss, val, times = (np.array([float(row[key]) for row in rows])
                            for key in ("train_loss", "val_accuracy", "training_time"))
        test = float(rows[-1]["test_accuracy"])
        if not all(np.isfinite(values).all() for values in (loss, val, times, test)):
            raise ValueError(f"{path}: non-finite metric for lr={rate:g}")
        if np.any((val < 0) | (val > 1)) or not 0 <= test <= 1 or np.any(times < 0):
            raise ValueError(f"{path}: accuracy must be a proportion and time must be nonnegative")
        cumulative = np.cumsum(times)
        if comparison:
            logged = np.array([float(row["cumulative_time"]) for row in rows])
            if not np.allclose(cumulative, logged):
                raise ValueError(f"{path}: cumulative time disagrees with epoch times")
            cumulative = logged
        histories[rate] = History(epochs, loss, val, cumulative, test)
    return histories


def read_confusion(path):
    columns = [str(label) for label in CLASSES]
    rows = read_rows(path, ["true_class", *columns])
    rows.sort(key=lambda row: int(row["true_class"]))
    if tuple(int(row["true_class"]) for row in rows) != CLASSES:
        raise ValueError(f"{path}: expected one row for each true class 0–17")
    counts = np.array([[int(row[column]) for column in columns] for row in rows])
    if np.any(counts < 0) or counts.sum() == 0:
        raise ValueError(f"{path}: invalid confusion counts")
    return counts


def save_plot(fig, path):
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_history(path, title, series, metric, colors, *, target=None):
    fig, axis = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    markers = ("o", "s", "^", "D", "v", "P", "X")
    for index, ((label, history), color) in enumerate(zip(series.items(), colors)):
        axis.plot(history.epochs, getattr(history, metric), color=color, label=label,
                  linewidth=2, marker=markers[index % len(markers)], markersize=3.5)
    if target is not None:
        axis.axhline(target, color="#555f6d", linewidth=1.4, linestyle="--",
                     label=f"Convergence target ({target:.1f})")

    epochs = sorted({int(epoch) for history in series.values() for epoch in history.epochs})
    is_accuracy = metric == "val_accuracy"
    axis.set(title=title, xlabel="Epoch", xticks=epochs,
             ylabel="Validation accuracy (%)" if is_accuracy else "Train loss")
    axis.set_ylim(bottom=0)
    if is_accuracy:
        axis.set_ylim(top=1)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.legend(frameon=False, ncols=2 if len(series) > 4 else 1)
    axis.grid(axis="y", alpha=0.23)
    axis.spines[["right", "top"]].set_visible(False)
    save_plot(fig, path)


def plot_test_accuracy(path, title, xlabel, scores, colors, *, highlight_best=False):
    fig, axis = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    values = np.array(list(scores.values()))
    best = np.isclose(values, values.max(), rtol=0, atol=1e-12)
    if highlight_best:
        colors = ["#087e65" if is_best else "#94afd1" for is_best in best]
    bars = axis.bar(list(scores), values, color=colors, width=0.64)
    for bar, value, is_best in zip(bars, values, best):
        axis.annotate(f"{value:.2%}", (bar.get_x() + bar.get_width() / 2, value),
                      xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                      fontweight="bold" if highlight_best and is_best else "normal")
    axis.set(title=title, xlabel=xlabel, ylabel="Test accuracy (%)",
             ylim=(0, max(1, float(values.max()) + 0.06)))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.23)
    axis.spines[["right", "top"]].set_visible(False)
    save_plot(fig, path)


def plot_confusion(path, name, rate, counts):
    row_totals = counts.sum(axis=1, keepdims=True)
    values = np.divide(counts, row_totals, out=np.zeros_like(counts, dtype=float), where=row_totals != 0)
    fig, axis = plt.subplots(figsize=(8.2, 7.6), layout="constrained")
    heatmap = axis.imshow(values, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    for true, predicted in zip(*np.nonzero(values)):
        value = values[true, predicted]
        axis.text(predicted, true, f"{value:.0%}", ha="center", va="center", fontsize=6.5,
                  color="white" if value > 0.55 else "#14283d")
    axis.set(title=f"{name} confusion matrix (lr={rate:g})", xlabel="Predicted class",
             ylabel="True class", xticks=CLASSES, yticks=CLASSES)
    fig.colorbar(heatmap, ax=axis, shrink=0.84, format=PercentFormatter(xmax=1, decimals=0),
                 label="Share of true class")
    save_plot(fig, path)


def summary_table(summaries, comparison):
    lines = [
        "| Optimizer | Best Learning Rate | Final Train Loss | Final Validation Accuracy | "
        "Test Accuracy | Convergence Epoch | Convergence Time (s) | Total Training Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in summaries.items():
        history = comparison[name]
        final_loss = float(row["final_train_loss"])
        final_val = float(row["final_val_accuracy"])
        test = float(row["test_accuracy"])
        total_time = float(row["total_training_time"])
        if not np.allclose([final_loss, final_val, test, total_time],
                           [history.train_loss[-1], history.val_accuracy[-1], history.test_accuracy,
                            history.cumulative_time[-1]]):
            raise ValueError(f"{name}: comparison/summary.csv disagrees with the final epoch log")

        matches = np.flatnonzero(history.train_loss <= TARGET_LOSS)
        epoch = time = "미도달"
        if matches.size:
            hit = matches[0]
            epoch = str(history.epochs[hit])
            time = f"{history.cumulative_time[hit]:.2f}"
        lines.append(f"| {name} | {float(row['best_lr']):g} | {final_loss:.5f} | {final_val:.2%} | "
                     f"{test:.2%} | {epoch} | {time} | {total_time:.2f} |")
    lines.extend(["", "수렴 기준은 Train Loss가 1.0 이하인 최초 에포크이며, 시간은 해당 에포크까지의 누적 학습 시간이다."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Plot a server experiment run and its best-rate comparison.")
    parser.add_argument("run_dir", type=Path, help="Downloaded run containing optimizer CSVs and comparison/")
    parser.add_argument("--output", type=Path, help="Output directory (default: data/figures/<run_dir name>)")
    args = parser.parse_args()
    output = args.output or PROJECT_ROOT / "data" / "figures" / args.run_dir.resolve().name
    comparison_dir = args.run_dir / "comparison"
    summary_columns = ("optimizer", "best_lr", "final_train_loss", "final_val_accuracy", "test_accuracy",
                       "total_training_time")
    rows = read_rows(comparison_dir / "summary.csv", summary_columns)
    summary_by_name = {row["optimizer"]: row for row in rows}
    if len(rows) != len(OPTIMIZER_COLORS) or summary_by_name.keys() != OPTIMIZER_COLORS.keys():
        raise ValueError("comparison/summary.csv must contain one row each for SGD, Momentum, and AdaGrad")
    summaries = {name: summary_by_name[name] for name in OPTIMIZER_COLORS}

    sweeps, comparisons, matrices = {}, {}, {}
    for name, row in summaries.items():
        rate = float(row["best_lr"])
        sweeps[name] = read_histories(args.run_dir / f"{name}.csv")
        histories = read_histories(comparison_dir / f"{name}.csv", comparison=True)
        if set(histories) != {rate}:
            raise ValueError(f"{name}: comparison log learning rate differs from comparison/summary.csv")
        comparisons[name] = histories[rate]
        matrices[name] = read_confusion(comparison_dir / f"{name}_confusion.csv")
        if not np.isclose(np.trace(matrices[name]) / matrices[name].sum(), comparisons[name].test_accuracy):
            raise ValueError(f"{name}: confusion matrix disagrees with the comparison test accuracy")
    table = summary_table(summaries, comparisons)
    config_path = args.run_dir / "config.json"
    if config_path.is_file() and json.loads(config_path.read_text(encoding="utf-8")).get(
        "selection_metric"
    ) == "test_accuracy":
        table += "\n서버 설정에서 학습률 선택에 사용한 지표는 테스트 정확도다.\n"

    within = output / "within"
    between = output / "comparison"
    within.mkdir(parents=True, exist_ok=True)
    between.mkdir(parents=True, exist_ok=True)
    for name, histories in sweeps.items():
        series = {f"lr={rate:g}": history for rate, history in histories.items()}
        colors = plt.colormaps["tab10"](np.arange(len(series)) % 10)
        plot_history(within / f"{name}_train_loss.png", f"{name} train loss by learning rate",
                     series, "train_loss", colors)
        plot_history(within / f"{name}_validation_accuracy.png", f"{name} validation accuracy by learning rate",
                     series, "val_accuracy", colors)
        scores = {f"{rate:g}": history.test_accuracy for rate, history in histories.items()}
        plot_test_accuracy(within / f"{name}_test_accuracy.png", f"{name} final test accuracy by learning rate",
                           "Learning rate", scores, colors, highlight_best=True)

    series = {f"{name} (lr={float(summaries[name]['best_lr']):g})": history
              for name, history in comparisons.items()}
    colors = list(OPTIMIZER_COLORS.values())
    plot_history(between / "train_loss.png", "Train loss at selected learning rates",
                 series, "train_loss", colors, target=TARGET_LOSS)
    plot_history(between / "validation_accuracy.png", "Validation accuracy at selected learning rates",
                 series, "val_accuracy", colors)
    scores = {name: history.test_accuracy for name, history in comparisons.items()}
    plot_test_accuracy(between / "test_accuracy.png", "Final test accuracy at selected learning rates",
                       "Optimizer", scores, colors)
    for name, counts in matrices.items():
        plot_confusion(between / f"{name}_confusion.png", name, float(summaries[name]["best_lr"]), counts)

    (between / "performance_table.md").write_text(table, encoding="utf-8")
    print(f"Saved 15 figures and one comparison table to {output.resolve()}")


if __name__ == "__main__":
    main()
