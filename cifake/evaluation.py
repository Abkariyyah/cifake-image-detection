"""Comparable validation or approved final-test evaluation."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .analysis import classification_metrics, plot_confusion
from .cnn import CifakeCNN, choose_device
from .data import VARIANTS, file_sha256, load_rgb_array, read_manifest, select_rows
from .metadata import run_metadata, write_json


def _cnn_probabilities(model: CifakeCNN, images: np.ndarray,
                       device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    probabilities = []
    with torch.no_grad():
        for offset in range(0, len(images), batch_size):
            batch = np.ascontiguousarray(images[offset:offset + batch_size].transpose(0, 3, 1, 2))
            logits = model(torch.from_numpy(batch).to(device))
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
    return np.array(probabilities)


def _plot_robustness(results: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    names = list(results)
    x = np.arange(len(names))
    for ax, (metric, title) in zip(axes, (("accuracy", "Accuracy"), ("f1_fake", "Fake-class F1"))):
        for offset, model in ((-0.18, "baseline"), (0.18, "cnn")):
            values = [results[name][model]["metrics"][metric] for name in names]
            ax.bar(x + offset, values, width=0.35, label=model.upper())
        ax.set_xticks(x, names, rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def _plot_errors(data_root: Path, rows: list[dict], predictions: np.ndarray,
                 model_name: str, output: Path) -> int:
    errors = [i for i, row in enumerate(rows) if row["label"] != int(predictions[i])]
    if not errors:
        return 0
    fig, axes = plt.subplots(1, min(8, len(errors)), figsize=(min(8, len(errors)) * 1.8, 2.4))
    axes = np.atleast_1d(axes)
    for ax, i in zip(axes, errors[:8]):
        with Image.open(data_root / rows[i]["path"]) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(f"True {rows[i]['label']} / Pred {int(predictions[i])}", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"{model_name} clean-image errors (0=real, 1=fake)")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return len(errors)


def verify_final_selection(selection_path: Path, manifest: Path,
                           baseline_dir: Path, cnn_dir: Path) -> dict:
    """Check the frozen validation choice before official test rows are loaded."""
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    audit = json.loads((manifest.parent / "audit.json").read_text(encoding="utf-8"))
    if audit["fixture"]:
        raise ValueError("Synthetic fixture manifests cannot be frozen for official test evaluation")
    artifact_root = manifest.parent.parent.resolve()
    baseline_run = json.loads((baseline_dir / "run.json").read_text(encoding="utf-8"))
    cnn_run = json.loads((cnn_dir / "run.json").read_text(encoding="utf-8"))
    if selection["selection_split"] != "validation" or selection["variants"] != list(VARIANTS):
        raise ValueError("Final selection must be frozen from the five validation conditions")
    selected_baseline = (artifact_root / selection["baseline_relative_dir"]).resolve()
    selected_cnn = (artifact_root / selection["cnn_relative_dir"]).resolve()
    if not selected_baseline.is_relative_to(artifact_root) or not selected_cnn.is_relative_to(artifact_root):
        raise ValueError("Frozen model path escapes the artifact directory")
    if selected_baseline != baseline_dir.resolve() or selected_cnn != cnn_dir.resolve():
        raise ValueError("Requested model directories differ from the frozen selection")
    if selection["manifest_sha256"] != file_sha256(manifest):
        raise ValueError("Final selection and training manifest differ")
    test_manifest = manifest.parent / "official_test_manifest.csv"
    if selection["official_test_manifest_sha256"] != file_sha256(test_manifest):
        raise ValueError("Official test manifest differs from the frozen selection")
    if selection["official_test_manifest_sha256"] != audit["official_test_manifest_sha256"]:
        raise ValueError("Official test manifest differs from the audit")
    if baseline_run.get("converged") is not True or baseline_run["convergence_warnings"]:
        raise ValueError("The selected baseline has not demonstrated convergence")
    if baseline_run["n_iter"] >= baseline_run["max_iter"]:
        raise ValueError("The selected baseline reached its iteration limit")
    if baseline_run["solver"] != "lbfgs" or baseline_run["C"] != 1.0:
        raise ValueError("The selected baseline differs from the planned solver or regularization")
    checks = {
        "baseline_model_sha256": baseline_dir / "baseline.joblib",
        "baseline_run_sha256": baseline_dir / "run.json",
        "baseline_configuration_sha256": baseline_dir / "configuration.json",
        "cnn_checkpoint_sha256": cnn_dir / "best_cnn.pt",
        "cnn_run_sha256": cnn_dir / "run.json",
    }
    for key, path in checks.items():
        if selection[key] != file_sha256(path):
            raise ValueError(f"Frozen {key} does not match {path}")
    if selection["cnn_best_epoch"] != cnn_run["best_epoch"] or selection["cnn_dropout"] != cnn_run["dropout"]:
        raise ValueError("The selected CNN configuration differs from its run record")
    prior_selection_path = artifact_root / "cnn_selection.json"
    if selection["prior_cnn_selection_sha256"] != file_sha256(prior_selection_path):
        raise ValueError("The original CNN selection record has changed")
    prior_selection = json.loads(prior_selection_path.read_text(encoding="utf-8"))
    if (prior_selection["selected_run"] != "adjusted" or
            prior_selection["checkpoint_sha256"] != selection["cnn_checkpoint_sha256"] or
            prior_selection["manifest_sha256"] != selection["manifest_sha256"]):
        raise ValueError("The final CNN differs from the adjusted model selected in Milestone 2")
    if prior_selection["validation_metrics_sha256"] != file_sha256(
            artifact_root / "validation_robustness" / "metrics.json"):
        raise ValueError("Original CNN selection validation metrics have changed")
    if any(run["manifest_sha256"] != selection["manifest_sha256"] or run["smoke"] or run["fixture"]
           for run in (baseline_run, cnn_run)):
        raise ValueError("The selected runs do not use the full audited manifest")
    metrics_path = (artifact_root / selection["validation_metrics_relative_path"]).resolve()
    if not metrics_path.is_relative_to(artifact_root):
        raise ValueError("Validation metrics path escapes the artifact directory")
    if selection["validation_metrics_sha256"] != file_sha256(metrics_path):
        raise ValueError("Frozen validation metrics have changed")
    validation = json.loads(metrics_path.read_text(encoding="utf-8"))
    if (validation["split"] != "validation" or validation["variants"] != list(VARIANTS)
            or validation["manifest_sha256"] != selection["manifest_sha256"]):
        raise ValueError("Frozen validation metrics use different data or conditions")
    for model, run in (("baseline", baseline_run), ("cnn", cnn_run)):
        if validation["results"]["clean"][model]["metrics"] != run["validation_metrics"]:
            raise ValueError(f"{model} clean validation metrics differ from its run record")
    return {"selection_sha256": file_sha256(selection_path),
            "official_test_manifest_sha256": selection["official_test_manifest_sha256"],
            "baseline_model_sha256": selection["baseline_model_sha256"],
            "cnn_checkpoint_sha256": selection["cnn_checkpoint_sha256"]}


def evaluate_models(data_root: Path, manifest: Path, baseline_dir: Path, cnn_dir: Path,
                    output_dir: Path, split: str = "validation", smoke: bool = False,
                    smoke_per_class: int = 8, allow_test_evaluation: bool = False,
                    batch_size: int = 128, device_name: str = "auto",
                    progress: bool = False,
                    final_selection: Path | None = None) -> dict:
    metadata = run_metadata(manifest, smoke, include_torch=True)
    if split not in {"validation", "test"}:
        raise ValueError("Only validation or test can be evaluated")
    source_hashes = {}
    if split == "test":
        if not allow_test_evaluation:
            raise PermissionError("Official test evaluation requires --allow-test-evaluation after approval")
        if smoke or metadata["fixture"]:
            raise ValueError("Smoke or fixture models cannot be evaluated on the official test set")
        if final_selection is None:
            raise ValueError("Official test evaluation requires a frozen final-selection record")
        source_hashes = verify_final_selection(final_selection, manifest, baseline_dir, cnn_dir)
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError("Official test output directory already contains files")
        test_manifest = manifest.parent / "official_test_manifest.csv"
        rows = read_manifest(test_manifest, {"test"})
    else:
        rows = select_rows(read_manifest(manifest, {"train", "validation"}),
                           "validation", smoke, smoke_per_class)

    baseline_run = json.loads((baseline_dir / "run.json").read_text(encoding="utf-8"))
    cnn_run = json.loads((cnn_dir / "run.json").read_text(encoding="utf-8"))
    for model_run in (baseline_run, cnn_run):
        if model_run["manifest_sha256"] != metadata["manifest_sha256"]:
            raise ValueError("Model and evaluation manifests do not match")
        if model_run["smoke"] != smoke or model_run["fixture"] != metadata["fixture"]:
            raise ValueError("Model and evaluation modes do not match")
    baseline = joblib.load(baseline_dir / "baseline.joblib")
    device = choose_device(device_name)
    checkpoint = torch.load(cnn_dir / "best_cnn.pt", map_location=device, weights_only=True)
    if checkpoint["manifest_sha256"] != metadata["manifest_sha256"]:
        raise ValueError("CNN checkpoint and evaluation manifest do not match")
    cnn = CifakeCNN(dropout=checkpoint["dropout"]).to(device)
    cnn.load_state_dict(checkpoint["state_dict"])
    y_true = np.array([row["label"] for row in rows], dtype=np.int64)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    clean_predictions = {}
    evaluation_started = time.perf_counter()
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("variant", "path", "label", "baseline_prediction",
                                                   "baseline_fake_probability", "cnn_prediction",
                                                   "cnn_fake_probability"))
        writer.writeheader()
        for variant in VARIANTS:
            started = time.perf_counter()
            images = load_rgb_array(rows, data_root, variant, progress=progress)
            transform_seconds = time.perf_counter() - started
            started = time.perf_counter()
            baseline_prob = baseline.predict_proba(images.reshape(len(images), -1))[:, 1]
            baseline_seconds = time.perf_counter() - started
            started = time.perf_counter()
            cnn_prob = _cnn_probabilities(cnn, images, device, batch_size)
            cnn_seconds = time.perf_counter() - started
            del images
            baseline_pred = (baseline_prob >= 0.5).astype(np.int64)
            cnn_pred = (cnn_prob >= 0.5).astype(np.int64)
            if variant == "clean":
                clean_predictions = {"baseline": baseline_pred, "cnn": cnn_pred}
            results[variant] = {
                "transformation_seconds": transform_seconds,
                "baseline": {"metrics": classification_metrics(y_true, baseline_pred),
                             "inference_seconds": baseline_seconds},
                "cnn": {"metrics": classification_metrics(y_true, cnn_pred),
                        "inference_seconds": cnn_seconds},
            }
            writer.writerows({"variant": variant, "path": row["path"], "label": row["label"],
                              "baseline_prediction": int(baseline_pred[i]),
                              "baseline_fake_probability": float(baseline_prob[i]),
                              "cnn_prediction": int(cnn_pred[i]),
                              "cnn_fake_probability": float(cnn_prob[i])}
                             for i, row in enumerate(rows))
            if progress:
                completed = len(results)
                elapsed = time.perf_counter() - evaluation_started
                remaining = elapsed * (len(VARIANTS) - completed) / completed
                print(f"{split.title()} variants: {completed}/{len(VARIANTS)} complete; "
                      f"~{remaining:.0f}s remaining at current rate.", flush=True)

    for model in ("baseline", "cnn"):
        for variant in VARIANTS:
            plot_confusion(results[variant][model]["metrics"]["confusion_matrix"],
                           f"{model.upper()}: {split} {variant}",
                           output_dir / f"{model}_{variant}_confusion.png")
        results["clean"][model]["error_count"] = _plot_errors(
            data_root, rows, clean_predictions[model], model, output_dir / f"{model}_errors.png")
        for variant in VARIANTS[1:]:
            for metric in ("accuracy", "f1_fake"):
                clean = results["clean"][model]["metrics"][metric]
                degraded = results[variant][model]["metrics"][metric]
                results[variant][model][f"{metric}_drop_percentage_points"] = 100 * (clean - degraded)
    _plot_robustness(results, output_dir / "robustness_comparison.png")
    summary = {**metadata, "split": split, "samples": len(rows),
               "device": str(device), "variants": list(VARIANTS),
               "source_hashes": source_hashes, "results": results}
    write_json(output_dir / "metrics.json", summary)
    return summary
