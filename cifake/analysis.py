"""EDA and plots shared by both classifiers."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from .data import LABELS, SEED, file_sha256, load_rgb_array, select_rows
from .metadata import run_metadata, write_json


def classification_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_fake": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_fake": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_fake": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def plot_confusion(matrix: list[list[int]], title: str, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["Real", "Fake"])
    ax.set_yticks([0, 1], ["Real", "Fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for y in range(2):
        for x in range(2):
            ax.text(x, y, str(matrix[y][x]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_curves(history: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    epochs = [row["epoch"] for row in history]
    for key, ax, ylabel in (("loss", axes[0], "Cross-entropy loss"),
                            ("accuracy", axes[1], "Accuracy")):
        ax.plot(epochs, [row[f"train_{key}"] for row in history], marker="o", label="Train")
        ax.plot(epochs, [row[f"validation_{key}"] for row in history], marker="o", label="Validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def edge_strength(images: np.ndarray) -> np.ndarray:
    """Mean absolute adjacent-pixel grayscale difference, in [0, 1]."""
    gray = images @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    horizontal = np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2))
    vertical = np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2))
    return (horizontal + vertical) / 2


def _sample_training_rows(training: list[dict], sample_per_class: int) -> list[dict]:
    rng = np.random.default_rng(SEED)
    sampled = []
    for label in LABELS.values():
        group = [row for row in training if row["label"] == label]
        indices = rng.choice(len(group), size=min(sample_per_class, len(group)), replace=False)
        sampled.extend(group[int(i)] for i in indices)
    return sampled


def _plot_sample_grid(sampled: list[dict], data_root: Path, output: Path) -> dict[str, list[str]]:
    fig, axes = plt.subplots(2, 5, figsize=(10, 5.2), layout="constrained")
    displayed = {}
    for row_index, (name, label) in enumerate(LABELS.items()):
        group = [row for row in sampled if row["label"] == label][:5]
        displayed[name] = [row["path"] for row in group]
        for col, ax in enumerate(axes[row_index]):
            ax.axis("off")
            if col < len(group):
                with Image.open(data_root / group[col]["path"]) as image:
                    ax.imshow(image.convert("RGB"))
                ax.set_title(name.title(), pad=4)
    fig.suptitle("Samples from the training split")
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return displayed


def regenerate_sample_grid(data_root: Path, manifest: Path, output_dir: Path,
                           sample_per_class: int = 1000,
                           original_grid: Path | None = None,
                           smoke: bool = False) -> dict:
    """Fix grid spacing while repeating the original seeded image selection."""
    from .data import read_manifest

    metadata = run_metadata(manifest, smoke=smoke)
    rows = read_manifest(manifest, {"train", "validation"})
    training = select_rows(rows, "train", False)
    sampled = _sample_training_rows(training, sample_per_class)
    output_dir.mkdir(parents=True, exist_ok=True)
    displayed = _plot_sample_grid(sampled, data_root, output_dir / "sample_grid_corrected.png")
    result = {**metadata, "sample_per_class": sample_per_class,
              "displayed_paths": displayed,
              "original_grid_sha256": file_sha256(original_grid) if original_grid else None}
    write_json(output_dir / "sample_grid_metadata.json", result)
    return result


def generate_eda(data_root: Path, manifest: Path, output_dir: Path,
                 smoke: bool = False, sample_per_class: int = 1000) -> dict:
    from .data import read_manifest

    metadata = run_metadata(manifest, smoke)
    rows = read_manifest(manifest, {"train", "validation"})
    training = select_rows(rows, "train", False)
    sampled = _sample_training_rows(training, sample_per_class)
    output_dir.mkdir(parents=True, exist_ok=True)

    counts = Counter(row["label"] for row in training)
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.bar(["Real", "Fake"], [counts[0], counts[1]], color=["#3377aa", "#d17a3e"])
    ax.set_ylabel("Training split images")
    ax.set_title("Training class distribution")
    fig.tight_layout()
    fig.savefig(output_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    displayed = _plot_sample_grid(sampled, data_root, output_dir / "sample_grid.png")

    images = load_rgb_array(sampled, data_root)
    labels = np.array([row["label"] for row in sampled])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, (name, label) in zip(axes, LABELS.items()):
        pixels = images[labels == label]
        for channel, color in enumerate(("red", "green", "blue")):
            ax.hist(pixels[..., channel].ravel(), bins=32, range=(0, 1),
                    histtype="step", density=True, color=color, label=color.title())
        ax.set_title(name.title())
        ax.set_xlabel("Normalized channel intensity")
        ax.legend()
    axes[0].set_ylabel("Density")
    fig.tight_layout()
    fig.savefig(output_dir / "rgb_histograms.png", dpi=150)
    plt.close(fig)

    strengths = edge_strength(images)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for name, label in LABELS.items():
        ax.hist(strengths[labels == label], bins=25, density=True, alpha=0.5,
                label=name.title())
    ax.set_xlabel("Mean absolute adjacent grayscale difference")
    ax.set_ylabel("Density")
    ax.set_title("Training image edge strength")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "edge_strength.png", dpi=150)
    plt.close(fig)

    result = {**metadata, "training_class_counts": {"REAL": counts[0], "FAKE": counts[1]},
              "sample_count_per_class": {name: int(sum(labels == label)) for name, label in LABELS.items()},
              "sample_grid_displayed_paths": displayed,
              "edge_method": "mean of absolute horizontal and vertical adjacent grayscale differences; grayscale = 0.299R + 0.587G + 0.114B"}
    write_json(output_dir / "eda_metadata.json", result)
    return result
