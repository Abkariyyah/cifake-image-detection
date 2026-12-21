"""Check that the final-test gate accepts only frozen, matching records."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from cifake.data import VARIANTS, file_sha256
from cifake.evaluation import verify_final_selection


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class FinalSelectionGateTests(unittest.TestCase):
    def test_frozen_hashes_and_convergence_are_required(self):
        with tempfile.TemporaryDirectory(prefix="cifake-selection-") as directory:
            root = Path(directory)
            manifest = root / "manifest/train_validation_manifest.csv"
            test_manifest = root / "manifest/official_test_manifest.csv"
            manifest.parent.mkdir()
            manifest.write_text("path,label,split,pixel_sha256\n")
            test_manifest.write_text("path,label,split,pixel_sha256\n")
            manifest_sha = file_sha256(manifest)
            test_sha = file_sha256(test_manifest)
            write_json(manifest.parent / "audit.json", {
                "fixture": False, "official_test_manifest_sha256": test_sha,
            })

            baseline_dir = root / "continuation/baseline_max_iter_2000"
            cnn_dir = root / "cnn_adjusted"
            baseline_dir.mkdir(parents=True)
            cnn_dir.mkdir()
            (baseline_dir / "baseline.joblib").write_bytes(b"baseline fixture")
            (cnn_dir / "best_cnn.pt").write_bytes(b"checkpoint fixture")
            write_json(baseline_dir / "configuration.json", {"max_iter": 2000})
            baseline_metrics = {"accuracy": 0.7}
            cnn_metrics = {"accuracy": 0.9}
            write_json(baseline_dir / "run.json", {
                "converged": True, "convergence_warnings": [], "n_iter": 1200,
                "max_iter": 2000, "solver": "lbfgs", "C": 1.0,
                "manifest_sha256": manifest_sha, "smoke": False, "fixture": False,
                "validation_metrics": baseline_metrics,
            })
            write_json(cnn_dir / "run.json", {
                "best_epoch": 14, "dropout": 0.6,
                "manifest_sha256": manifest_sha, "smoke": False, "fixture": False,
                "validation_metrics": cnn_metrics,
            })
            write_json(root / "validation_robustness/metrics.json", {})
            write_json(root / "cnn_selection.json", {
                "selected_run": "adjusted", "manifest_sha256": manifest_sha,
                "checkpoint_sha256": file_sha256(cnn_dir / "best_cnn.pt"),
                "validation_metrics_sha256": file_sha256(root / "validation_robustness/metrics.json"),
            })
            validation_path = root / "continuation/validation_max_iter_2000/metrics.json"
            write_json(validation_path, {
                "split": "validation", "variants": list(VARIANTS),
                "manifest_sha256": manifest_sha,
                "results": {"clean": {"baseline": {"metrics": baseline_metrics},
                                      "cnn": {"metrics": cnn_metrics}}},
            })
            selection_path = root / "continuation/final_selection.json"
            selection = {
                "selection_split": "validation", "variants": list(VARIANTS),
                "manifest_sha256": manifest_sha,
                "official_test_manifest_sha256": test_sha,
                "baseline_relative_dir": str(baseline_dir.relative_to(root)),
                "cnn_relative_dir": str(cnn_dir.relative_to(root)),
                "baseline_model_sha256": file_sha256(baseline_dir / "baseline.joblib"),
                "baseline_run_sha256": file_sha256(baseline_dir / "run.json"),
                "baseline_configuration_sha256": file_sha256(baseline_dir / "configuration.json"),
                "cnn_checkpoint_sha256": file_sha256(cnn_dir / "best_cnn.pt"),
                "cnn_run_sha256": file_sha256(cnn_dir / "run.json"),
                "cnn_best_epoch": 14, "cnn_dropout": 0.6,
                "prior_cnn_selection_sha256": file_sha256(root / "cnn_selection.json"),
                "validation_metrics_relative_path": str(validation_path.relative_to(root)),
                "validation_metrics_sha256": file_sha256(validation_path),
            }
            write_json(selection_path, selection)
            verified = verify_final_selection(selection_path, manifest, baseline_dir, cnn_dir)
            self.assertEqual(verified["baseline_model_sha256"], selection["baseline_model_sha256"])
            (cnn_dir / "best_cnn.pt").write_bytes(b"changed checkpoint")
            with self.assertRaises(ValueError):
                verify_final_selection(selection_path, manifest, baseline_dir, cnn_dir)


if __name__ == "__main__":
    unittest.main()
