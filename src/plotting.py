"""All figures: benchmark comparison, confusion matrices and training curves."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src.evaluation import ModelResult, confusion

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 11})

# One stable colour per model, RoBERTa highlighted as the proposed method.
COLORS = {"svm": "#9aa5b1", "cnn": "#6c8ebf", "bert": "#3f6fb0", "roberta": "#c0392b"}


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_class_balance(dataset, path: Path) -> None:
    counts = dataset.train[config.LABEL_COLUMN].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.bar([dataset.label_names[i] for i in counts.index], counts.values, color="#3f6fb0")
    ax.set_ylabel("training examples")
    ax.set_title("Class balance")
    _save(fig, path)


def plot_benchmark(summary: pd.DataFrame, path: Path, metric: str = "accuracy",
                   show_targets: bool = True) -> None:
    summary = summary.set_index("model").reindex(config.MODELS).dropna(subset=[metric])
    labels = [config.DISPLAY_NAMES[k] for k in summary.index]
    colors = [COLORS[k] for k in summary.index]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(labels, summary[metric], color=colors, width=0.62)
    ax.set_xlim(-0.75, len(labels) - 0.25)
    for bar, value in zip(bars, summary[metric]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.1%}",
                ha="center", va="bottom", fontweight="bold")

    if show_targets:
        targets = [config.LITERATURE_TARGETS[k] for k in summary.index]
        ax.scatter(range(len(labels)), targets, marker="_", s=900, color="#333333",
                   linewidths=2, label="literature estimate", zorder=3)
        ax.legend(loc="lower right", frameon=False)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"Model comparison — test {metric.replace('_', ' ')}")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, path)


def plot_metric_grid(summary: pd.DataFrame, path: Path) -> None:
    metrics = ["accuracy", "precision", "recall", "f1"]
    summary = summary.set_index("model").reindex(config.MODELS).dropna(subset=metrics)
    x = np.arange(len(metrics))
    width = 0.8 / len(summary)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, (key, row) in enumerate(summary.iterrows()):
        ax.bar(x + i * width, [row[m] for m in metrics], width,
               label=config.DISPLAY_NAMES[key], color=COLORS[key])
    ax.set_xticks(x + width * (len(summary) - 1) / 2)
    ax.set_xticklabels([m.title() for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title("Metrics across models")
    ax.legend(frameon=False, ncol=len(summary))
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, path)


def plot_confusion(result: ModelResult, path: Path) -> None:
    matrix = confusion(result)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(result.num_labels), result.label_names, rotation=30, ha="right")
    ax.set_yticks(range(result.num_labels), result.label_names)
    threshold = matrix.max() / 2
    for i in range(result.num_labels):
        for j in range(result.num_labels):
            ax.text(j, i, matrix[i, j], ha="center", va="center",
                    color="white" if matrix[i, j] > threshold else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{config.DISPLAY_NAMES[result.key]} — confusion")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, path)


def plot_cnn_history(result: ModelResult, path: Path) -> None:
    history = result.history or {}
    if not history.get("train_loss"):
        return
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax1 = plt.subplots(figsize=(6, 3.6))
    ax1.plot(epochs, history["train_loss"], "o-", color="#c0392b", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss", color="#c0392b")
    ax2 = ax1.twinx()
    ax2.plot(epochs, history["val_accuracy"], "s-", color="#3f6fb0", label="val accuracy")
    ax2.set_ylabel("val accuracy", color="#3f6fb0")
    ax1.set_title("TextCNN training")
    _save(fig, path)


def plot_transformer_history(result: ModelResult, path: Path) -> None:
    history = (result.history or {}).get("eval") or []
    if not history:
        return
    frame = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    if "eval_f1" in frame:
        ax.plot(frame["epoch"], frame["eval_f1"], "o-", color="#c0392b", label="val F1")
    if "eval_accuracy" in frame:
        ax.plot(frame["epoch"], frame["eval_accuracy"], "s-", color="#3f6fb0", label="val accuracy")
    ax.set_xlabel("epoch")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"{config.DISPLAY_NAMES[result.key]} fine-tuning")
    ax.legend(frameon=False)
    _save(fig, path)
