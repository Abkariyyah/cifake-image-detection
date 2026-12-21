"""Dataset auditing, fixed splits, and shared image preprocessing."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from sklearn.model_selection import train_test_split

LABELS = {"REAL": 0, "FAKE": 1}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
IMAGE_SIZE = (32, 32)
SEED = 42
VARIANTS = ("clean", "blur_0.5", "blur_1", "jpeg_70", "jpeg_30")
FIELDS = ("path", "label", "split", "pixel_sha256")


def _image_paths(root: Path, split: str, class_name: str) -> list[Path]:
    folder = root / split / class_name
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {folder}")
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"No images found in {folder}")
    return paths


def _scan_image(path: Path, root: Path, split: str, label: int) -> dict[str, str | int]:
    with Image.open(path) as source:
        if source.size != IMAGE_SIZE:
            raise ValueError(f"Expected 32x32 image, got {source.size}: {path}")
        rgb = source.convert("RGB")
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
    return {"path": path.relative_to(root).as_posix(), "label": label,
            "split": split, "pixel_sha256": digest}


def _write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _show_progress(stage: str, completed: int, total: int, started: float) -> None:
    elapsed = time.perf_counter() - started
    remaining = elapsed * (total - completed) / completed if completed else 0
    print(f"{stage}: {completed:,}/{total:,} ({elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining)",
          flush=True)


def prepare_manifest(data_root: Path, output_dir: Path, fixture: bool = False,
                     progress: bool = False) -> dict:
    """Audit both official folders, then split only the official training images."""
    root = data_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    paths = {(split, name): _image_paths(root, split, name)
             for split in ("train", "test") for name in LABELS}
    counts = {split: {name: len(paths[split, name]) for name in LABELS}
              for split in ("train", "test")}
    if not fixture:
        expected = {"train": {"REAL": 50000, "FAKE": 50000},
                    "test": {"REAL": 10000, "FAKE": 10000}}
        if counts != expected:
            raise ValueError(f"Official CIFAKE counts differ: {counts}; expected {expected}")

    scanned = {"train": [], "test": []}
    total = sum(len(group) for group in paths.values())
    completed = 0
    started = time.perf_counter()
    for split in ("train", "test"):
        for name in LABELS:
            for path in paths[split, name]:
                scanned[split].append(_scan_image(path, root, split, LABELS[name]))
                completed += 1
                if progress and (completed % 5000 == 0 or completed == total):
                    _show_progress("Audit RGB pixels", completed, total, started)
    test_hashes = Counter(row["pixel_sha256"] for row in scanned["test"])
    train_groups = defaultdict(list)
    for row in scanned["train"]:
        train_groups[row["pixel_sha256"]].append(row)

    retained, excluded = [], []
    exclusion_counts = Counter()
    for digest, group in train_groups.items():
        group.sort(key=lambda row: row["path"])
        if digest in test_hashes:
            reason, removed = "matches_official_test", group
        elif len({row["label"] for row in group}) > 1:
            reason, removed = "conflicting_training_labels", group
        else:
            retained.append(group[0])
            reason, removed = "duplicate_training_pixels", group[1:]
        for row in removed:
            excluded.append({**row, "reason": reason})
            exclusion_counts[reason] += 1

    retained.sort(key=lambda row: row["path"])
    labels = [row["label"] for row in retained]
    if min(Counter(labels).values(), default=0) < 2 or len(set(labels)) != 2:
        raise ValueError("At least two retained images per class are needed for stratification")
    train_indices, validation_indices = train_test_split(
        np.arange(len(retained)), test_size=0.2, random_state=SEED, stratify=labels
    )
    train_ids, validation_ids = set(train_indices), set(validation_indices)
    if train_ids & validation_ids:
        raise AssertionError("Training and validation indices overlap")
    for i, row in enumerate(retained):
        row["split"] = "train" if i in train_ids else "validation"
    retained.sort(key=lambda row: (row["split"], row["path"]))
    excluded.sort(key=lambda row: row["path"])
    test_rows = sorted(scanned["test"], key=lambda row: row["path"])

    train_hashes = {row["pixel_sha256"] for row in retained if row["split"] == "train"}
    val_hashes = {row["pixel_sha256"] for row in retained if row["split"] == "validation"}
    retained_paths = {row["path"] for row in retained}
    test_paths = {row["path"] for row in scanned["test"]}
    if len(retained_paths) != len(retained) or len(test_paths) != len(scanned["test"]) or retained_paths & test_paths:
        raise AssertionError("Image paths leak across splits")
    if train_hashes & val_hashes or (train_hashes | val_hashes) & set(test_hashes):
        raise AssertionError("Image content leaks across splits")

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_manifest = output_dir / "train_validation_manifest.csv"
    test_manifest = output_dir / "official_test_manifest.csv"
    _write_csv(train_manifest, retained, FIELDS)
    _write_csv(test_manifest, test_rows, FIELDS)
    _write_csv(output_dir / "excluded_training_images.csv", excluded, FIELDS + ("reason",))
    audit = {
        "data_root": str(root), "fixture": fixture, "seed": SEED,
        "split_method": "stratified 80/20 after exact RGB-pixel deduplication",
        "raw_counts": counts,
        "retained_counts": {
            split: {name: sum(row["split"] == split and row["label"] == label for row in retained)
                    for name, label in LABELS.items()}
            for split in ("train", "validation")
        },
        "excluded_training_counts": dict(exclusion_counts),
        "official_test_duplicate_groups": sum(n > 1 for n in test_hashes.values()),
        "cross_split_pixel_overlap": 0,
        "cross_split_path_overlap": 0,
        "train_validation_manifest_sha256": file_sha256(train_manifest),
        "official_test_manifest_sha256": file_sha256(test_manifest),
        "pixel_hash_method": "SHA-256 of decoded 32x32 RGB bytes",
    }
    (output_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def read_manifest(path: Path, allowed_splits: set[str]) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(set(row) != set(FIELDS) for row in rows):
        raise ValueError(f"Empty or invalid manifest: {path}")
    if any(row["split"] not in allowed_splits or int(row["label"]) not in LABELS.values()
           for row in rows):
        raise ValueError(f"Invalid split or label in {path}")
    if len({row["path"] for row in rows}) != len(rows):
        raise ValueError(f"Repeated path in {path}")
    if len({row["pixel_sha256"] for row in rows}) != len(rows) and allowed_splits != {"test"}:
        raise ValueError(f"Repeated image content in {path}")
    for row in rows:
        row["label"] = int(row["label"])
    return rows


def select_rows(rows: list[dict], split: str, smoke: bool, per_class: int = 8) -> list[dict]:
    selected = sorted((row for row in rows if row["split"] == split), key=lambda row: row["path"])
    if smoke:
        selected = [row for label in LABELS.values()
                    for row in [r for r in selected if r["label"] == label][:per_class]]
    if len({row["label"] for row in selected}) != 2:
        raise ValueError(f"Both classes required in {split} selection")
    return selected


def _source_path(root: Path, row: dict) -> Path:
    root = root.resolve()
    path = (root / row["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Manifest path escapes dataset root: {row['path']}")
    return path


def transform_image(image: Image.Image, variant: str) -> Image.Image:
    rgb = image.convert("RGB")
    if variant == "clean":
        return rgb
    if variant.startswith("blur_") and variant in VARIANTS:
        return rgb.filter(ImageFilter.GaussianBlur(radius=float(variant.split("_")[1])))
    if variant.startswith("jpeg_") and variant in VARIANTS:
        buffer = io.BytesIO()
        rgb.save(buffer, format="JPEG", quality=int(variant.split("_")[1]), subsampling=0)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")
    raise ValueError(f"Unknown image variant: {variant}")


def load_rgb_array(rows: list[dict], data_root: Path, variant: str = "clean",
                   progress: bool = False) -> np.ndarray:
    images = np.empty((len(rows), 32, 32, 3), dtype=np.float32)
    started = time.perf_counter()
    for i, row in enumerate(rows):
        with Image.open(_source_path(data_root, row)) as source:
            if source.size != IMAGE_SIZE:
                raise ValueError(f"Image size changed after manifest creation: {row['path']}")
            rgb = source.convert("RGB")
            if hashlib.sha256(rgb.tobytes()).hexdigest() != row["pixel_sha256"]:
                raise ValueError(f"Image content changed after manifest creation: {row['path']}")
            images[i] = np.asarray(transform_image(rgb, variant), dtype=np.float32) / 255.0
        if progress and ((i + 1) % 5000 == 0 or i + 1 == len(rows)):
            _show_progress(f"Load {variant} images", i + 1, len(rows), started)
    return images


class ManifestImageDataset:
    """PyTorch-compatible dataset without a torchvision dependency."""

    def __init__(self, rows: list[dict], data_root: Path):
        self.rows = rows
        self.data_root = data_root

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        image = load_rgb_array([self.rows[index]], self.data_root)[0]
        return np.ascontiguousarray(image.transpose(2, 0, 1)), self.rows[index]["label"]
