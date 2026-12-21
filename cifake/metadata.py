"""Small helpers for honest, machine-readable run records."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from .data import file_sha256


def package_versions(include_torch: bool = False) -> dict[str, str]:
    packages = ["numpy", "scikit-learn", "Pillow", "matplotlib", "joblib"]
    if include_torch:
        packages.append("torch")
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def run_metadata(manifest: Path, smoke: bool, include_torch: bool = False) -> dict:
    audit_path = manifest.parent / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    actual_sha256 = file_sha256(manifest)
    if actual_sha256 != audit["train_validation_manifest_sha256"]:
        raise ValueError("Training/validation manifest differs from its audit record")
    if audit["fixture"] and not smoke:
        raise ValueError("A synthetic fixture manifest may only be used in smoke mode")
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "package_versions": package_versions(include_torch),
        "manifest_sha256": actual_sha256,
        "fixture": audit["fixture"],
        "smoke": smoke,
        "seed": audit["seed"],
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
