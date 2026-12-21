"""L2 logistic-regression baseline on normalized RGB pixels."""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from .analysis import classification_metrics, plot_confusion
from .data import SEED, load_rgb_array, read_manifest, select_rows
from .metadata import run_metadata, write_json


def train_baseline(data_root: Path, manifest: Path, output_dir: Path,
                   smoke: bool = False, smoke_per_class: int = 8,
                   max_iter: int = 1000, progress: bool = False) -> dict:
    metadata = run_metadata(manifest, smoke)
    rows = read_manifest(manifest, {"train", "validation"})
    train_rows = select_rows(rows, "train", smoke, smoke_per_class)
    validation_rows = select_rows(rows, "validation", smoke, smoke_per_class)
    y_train = np.array([row["label"] for row in train_rows], dtype=np.int64)
    y_validation = np.array([row["label"] for row in validation_rows], dtype=np.int64)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "configuration.json", {
        **metadata, "model": "L2 logistic regression", "solver": "lbfgs",
        "C": 1.0, "max_iter": max_iter,
        "training_samples": len(train_rows), "validation_samples": len(validation_rows),
    })

    # float32 keeps the 80,000 x 3,072 training array near 0.92 GiB.
    x_train = load_rgb_array(train_rows, data_root, progress=progress).reshape(len(train_rows), -1)
    model = LogisticRegression(penalty="l2", C=1.0, max_iter=max_iter,
                               random_state=SEED, solver="lbfgs")
    if progress:
        print(f"Baseline fit started: {len(train_rows):,} images; solver progress is not exposed."
              " Timing will be recorded on completion.", flush=True)
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x_train, y_train)
    training_seconds = time.perf_counter() - started
    del x_train
    if progress:
        print(f"Baseline fit finished in {training_seconds:.1f}s after {int(model.n_iter_[0])} iterations.",
              flush=True)

    x_validation = load_rgb_array(validation_rows, data_root, progress=progress).reshape(len(validation_rows), -1)
    predictions = model.predict(x_validation)
    metrics = classification_metrics(y_validation, predictions)
    del x_validation
    joblib.dump(model, output_dir / "baseline.joblib")
    plot_confusion(metrics["confusion_matrix"], "Logistic regression: validation",
                   output_dir / "validation_confusion.png")
    convergence_warnings = [str(w.message) for w in caught
                            if issubclass(w.category, ConvergenceWarning)]
    result = {
        **metadata, "model": "L2 logistic regression", "solver": "lbfgs",
        "C": 1.0, "max_iter": max_iter, "n_iter": int(model.n_iter_[0]),
        "convergence_warnings": convergence_warnings,
        "converged": not convergence_warnings and int(model.n_iter_[0]) < max_iter,
        "training_seconds": training_seconds,
        "training_samples": len(train_rows), "validation_samples": len(validation_rows),
        "validation_metrics": metrics,
    }
    write_json(output_dir / "run.json", result)
    return result
