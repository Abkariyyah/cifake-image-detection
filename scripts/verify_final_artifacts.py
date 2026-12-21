"""Check exported CIFAKE records without loading data or running models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile


ARCHIVES = {
    "cifake-artifacts-export.zip": "6e8fdfed10bea13ce01710992dffac9978431d2fb02f437f7ad9b15cf77a3b91",
    "cifake-continuation-export.zip": "f111f481fc3b0786f90a102ef115a4689a9ddb6e3c27ea147d26743e9ec5299b",
    "cifake-final-test-export.zip": "4d5beaecdfa8dd88f719120c917a7d22588b5a1a159124510b960959c5aef686",
}
VARIANTS = ("clean", "blur_0.5", "blur_1", "jpeg_70", "jpeg_30")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def check_archives(downloads: Path, root: Path) -> None:
    names = set()
    for filename, expected in ARCHIVES.items():
        archive_path = downloads / filename
        require(digest(archive_path) == expected, f"Archive hash: {filename}")
        with ZipFile(archive_path) as archive:
            require(archive.testzip() is None, f"Damaged archive: {filename}")
            for member in archive.namelist():
                require(member not in names, f"Repeated archive member: {member}")
                names.add(member)
                extracted = root / member
                require(extracted.is_file() and extracted.read_bytes() == archive.read(member),
                        f"Extracted file differs: {member}")
    actual = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}
    require(actual == names, "Extracted file set differs from the three archives")
    print(f"Archives: 3 verified, {len(names)} extracted files match")


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_manifests(root: Path) -> tuple[dict, dict[str, int], set[str]]:
    folder = root / "manifest"
    audit = read_json(folder / "audit.json")
    train_path = folder / "train_validation_manifest.csv"
    test_path = folder / "official_test_manifest.csv"
    require(digest(train_path) == audit["train_validation_manifest_sha256"], "Training manifest hash")
    require(digest(test_path) == audit["official_test_manifest_sha256"], "Test manifest hash")
    rows = read_rows(train_path) + read_rows(test_path)
    require(len(rows) == 118702, "Retained image count")
    counts = Counter(row["split"] for row in rows)
    require(counts == {"train": 78961, "validation": 19741, "test": 20000}, "Split counts")
    by_split = defaultdict(set)
    for row in rows:
        require(row["path"].startswith("test/" if row["split"] == "test" else "train/"),
                "Manifest path and split differ")
        by_split[row["split"]].add(row["pixel_sha256"])
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        require(not by_split[left] & by_split[right], f"Exact pixel overlap: {left}/{right}")
    require(len({row["path"] for row in rows}) == len(rows), "Repeated manifest path")
    excluded = read_rows(folder / "excluded_training_images.csv")
    reasons = Counter(row["reason"] for row in excluded)
    require(reasons == audit["excluded_training_counts"], "Exclusion counts")
    require(audit["seed"] == 42 and not audit["fixture"], "Manifest seed or fixture")
    print(f"Manifests: {dict(counts)}, exclusions {dict(reasons)}, no cross-split pixel overlap")
    return audit, counts, {row["path"] for row in read_rows(test_path)}


def check_selection(root: Path, audit: dict) -> dict:
    selection_path = root / "continuation/final_selection.json"
    selection = read_json(selection_path)
    require(digest(selection_path) == "e8ffcaa219121693a6476a13209c012a16291efa145f3556bf1b3574092469ca",
            "Final selection hash")
    require(selection["selection_split"] == "validation" and tuple(selection["variants"]) == VARIANTS,
            "Selection split or conditions")
    require(selection["manifest_sha256"] == audit["train_validation_manifest_sha256"], "Selection manifest")
    require(selection["official_test_manifest_sha256"] == audit["official_test_manifest_sha256"],
            "Selection test manifest")
    baseline = root / selection["baseline_relative_dir"]
    cnn = root / selection["cnn_relative_dir"]
    require(baseline.resolve() == (root / "continuation/baseline_max_iter_2000").resolve(), "Baseline path")
    require(cnn.resolve() == (root / "cnn_adjusted").resolve(), "CNN path")
    for key, path in {
        "baseline_model_sha256": baseline / "baseline.joblib",
        "baseline_run_sha256": baseline / "run.json",
        "baseline_configuration_sha256": baseline / "configuration.json",
        "cnn_checkpoint_sha256": cnn / "best_cnn.pt",
        "cnn_run_sha256": cnn / "run.json",
        "prior_cnn_selection_sha256": root / "cnn_selection.json",
        "validation_metrics_sha256": root / selection["validation_metrics_relative_path"],
    }.items():
        require(selection[key] == digest(path), f"Selection hash: {key}")
    original = read_json(root / "baseline/run.json")
    revised = read_json(baseline / "run.json")
    adjusted = read_json(cnn / "run.json")
    require(original["max_iter"] == original["n_iter"] == 1000 and original["convergence_warnings"],
            "Original convergence record")
    require(revised["converged"] and not revised["convergence_warnings"]
            and revised["n_iter"] == 1408 and revised["max_iter"] == 2000, "Revised convergence")
    for field in ("seed", "solver", "C", "manifest_sha256", "training_samples", "validation_samples"):
        require(original[field] == revised[field], f"Baseline setting changed: {field}")
    require(adjusted["best_epoch"] == selection["cnn_best_epoch"] == 14
            and adjusted["dropout"] == selection["cnn_dropout"] == 0.6, "Selected CNN setting")
    require(read_json(root / "cnn_selection.json")["checkpoint_sha256"] == selection["cnn_checkpoint_sha256"],
            "Original CNN selection changed")
    for model, directory in (("baseline", baseline), ("cnn", cnn)):
        run = read_json(directory / "run.json")
        config = read_json(directory / "configuration.json")
        for key, value in config.items():
            if key in run:
                require(run[key] == value, f"{model} configuration differs: {key}")
        require(run["manifest_sha256"] == audit["train_validation_manifest_sha256"],
                f"{model} manifest differs")
    print("Selection: hashes and converged baseline verified; original experiments preserved")
    return selection


def check_training_and_validation(root: Path, audit: dict, selection: dict) -> None:
    manifest_hash = audit["train_validation_manifest_sha256"]
    eda = read_json(root / "eda/eda_metadata.json")
    corrected = read_json(root / "continuation/eda/sample_grid_metadata.json")
    require(eda["manifest_sha256"] == corrected["manifest_sha256"] == manifest_hash,
            "EDA manifest differs")
    require(eda["training_class_counts"] == audit["retained_counts"]["train"], "EDA class counts")
    require(corrected["original_grid_sha256"] == digest(root / "eda/sample_grid.png"),
            "Corrected grid original hash")
    for filename in ("class_distribution.png", "sample_grid.png", "rgb_histograms.png", "edge_strength.png"):
        require((root / "eda" / filename).is_file(), f"Missing EDA figure: {filename}")
    for name, dropout, epoch in (("cnn_initial", 0.5, 12), ("cnn_adjusted", 0.6, 14)):
        directory = root / name
        run = read_json(directory / "run.json")
        config = read_json(directory / "configuration.json")
        history = read_rows(directory / "history.csv")
        require(run["manifest_sha256"] == config["manifest_sha256"] == manifest_hash,
                f"CNN manifest: {name}")
        require(run["dropout"] == config["dropout"] == dropout and run["best_epoch"] == epoch,
                f"CNN setting: {name}")
        require(len(history) == 15 and int(min(history, key=lambda row: float(row["validation_loss"]))["epoch"]) == epoch,
                f"CNN history: {name}")
        require((directory / "best_cnn.pt").is_file() and (directory / "training_curves.png").is_file(),
                f"CNN outputs: {name}")
    decision = read_json(root / "cnn_adjusted/adjustment_decision.json")
    require(decision["initial_history_sha256"] == digest(root / "cnn_initial/history.csv"),
            "Adjustment evidence history")
    require(decision["changed_parameters"] == {"dropout": {"initial": 0.5, "adjusted": 0.6}},
            "CNN adjustment parameters")
    original = read_json(root / "validation_robustness/metrics.json")
    revised = read_json(root / selection["validation_metrics_relative_path"])
    require(original["split"] == revised["split"] == "validation" and
            original["manifest_sha256"] == revised["manifest_sha256"] == manifest_hash,
            "Validation manifest")
    require(tuple(original["variants"]) == tuple(revised["variants"]) == VARIANTS,
            "Validation conditions")
    original_baseline = read_json(root / "baseline/run.json")
    revised_baseline = read_json(root / selection["baseline_relative_dir"] / "run.json")
    cnn = read_json(root / "cnn_adjusted/run.json")
    require(original["results"]["clean"]["baseline"]["metrics"] == original_baseline["validation_metrics"],
            "Original baseline validation")
    require(revised["results"]["clean"]["baseline"]["metrics"] == revised_baseline["validation_metrics"],
            "Revised baseline validation")
    for variant in VARIANTS:
        require(original["results"][variant]["cnn"]["metrics"] ==
                revised["results"][variant]["cnn"]["metrics"], f"Frozen CNN validation: {variant}")
    require(revised["results"]["clean"]["cnn"]["metrics"] == cnn["validation_metrics"],
            "CNN clean validation")
    print("EDA, both CNN histories, dropout decision, and both validation records verified")


def check_predictions(root: Path, selection: dict, official_paths: set[str]) -> dict:
    test_dir = root / "final_test"
    metrics_path = test_dir / "metrics.json"
    require(digest(metrics_path) == "d992b46e0b1b0c0c33eea0d150c79a96d6afb473e0699e9452b418c27802c413",
            "Final metrics hash")
    record = read_json(metrics_path)
    require(record["split"] == "test" and record["samples"] == 20000
            and tuple(record["variants"]) == VARIANTS, "Final test metadata")
    require(record["manifest_sha256"] == selection["manifest_sha256"], "Final test manifest")
    require(record["source_hashes"]["selection_sha256"] == digest(root / "continuation/final_selection.json"),
            "Final test selection hash")
    for key in ("baseline_model_sha256", "cnn_checkpoint_sha256", "official_test_manifest_sha256"):
        require(record["source_hashes"][key] == selection[key], f"Final test source: {key}")
    labels = {row["path"]: int(row["label"]) for row in read_rows(root / "manifest/official_test_manifest.csv")}
    require(set(labels) == official_paths, "Test manifest paths")
    grouped = defaultdict(list)
    for row in read_rows(test_dir / "predictions.csv"):
        grouped[row["variant"]].append(row)
    require(set(grouped) == set(VARIANTS), "Prediction variants")
    for variant in VARIANTS:
        rows = grouped[variant]
        require(len(rows) == 20000 and {row["path"] for row in rows} == official_paths,
                f"Test IDs: {variant}")
        require(all(int(row["label"]) == labels[row["path"]] for row in rows), f"Test labels: {variant}")
        for model in ("baseline", "cnn"):
            cm = [[0, 0], [0, 0]]
            for row in rows:
                truth = int(row["label"])
                predicted = int(row[f"{model}_prediction"])
                probability = float(row[f"{model}_fake_probability"])
                require(predicted == int(probability >= 0.5), "Prediction threshold changed")
                cm[truth][predicted] += 1
            tn, fp = cm[0]
            fn, tp = cm[1]
            calculated = {
                "accuracy": (tn + tp) / 20000,
                "precision_fake": tp / (tp + fp),
                "recall_fake": tp / (tp + fn),
                "f1_fake": 2 * tp / (2 * tp + fp + fn),
            }
            saved = record["results"][variant][model]["metrics"]
            require(cm == saved["confusion_matrix"], f"Confusion matrix: {variant}/{model}")
            require(all(math.isclose(value, saved[key], abs_tol=1e-12)
                        for key, value in calculated.items()), f"Metric: {variant}/{model}")
            require((test_dir / f"{model}_{variant}_confusion.png").is_file(),
                    f"Missing confusion figure: {variant}/{model}")
        if variant != "clean":
            for model in ("baseline", "cnn"):
                for key in ("accuracy", "f1_fake"):
                    clean = record["results"]["clean"][model]["metrics"][key]
                    perturbed = record["results"][variant][model]["metrics"][key]
                    actual = record["results"][variant][model][f"{key}_drop_percentage_points"]
                    require(math.isclose(100 * (clean - perturbed), actual, abs_tol=1e-10),
                            f"Percentage point drop: {variant}/{model}/{key}")
    for model in ("baseline", "cnn"):
        require((test_dir / f"{model}_errors.png").is_file(), f"Missing {model} errors")
    require((test_dir / "robustness_comparison.png").is_file(), "Missing robustness figure")
    print("Official test: 100,000 prediction rows, 20,000 shared IDs per condition; metrics agree")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/colab_run"))
    arguments = parser.parse_args()
    check_archives(arguments.downloads, arguments.artifacts)
    audit, _, paths = check_manifests(arguments.artifacts)
    selection = check_selection(arguments.artifacts, audit)
    check_training_and_validation(arguments.artifacts, audit, selection)
    record = check_predictions(arguments.artifacts, selection, paths)
    for variant in VARIANTS:
        baseline = record["results"][variant]["baseline"]["metrics"]["accuracy"]
        cnn = record["results"][variant]["cnn"]["metrics"]["accuracy"]
        print(f"{variant}: baseline {baseline:.5%}; CNN {cnn:.5%}")


if __name__ == "__main__":
    main()
