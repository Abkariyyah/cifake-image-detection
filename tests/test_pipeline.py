"""Small synthetic fixtures for pipeline integrity and execution checks."""

from __future__ import annotations

import tempfile
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from cifake.data import (VARIANTS, file_sha256, load_rgb_array, prepare_manifest, read_manifest,
                         transform_image)


class PipelineSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="cifake-smoke-")
        cls.root = Path(cls.temporary.name)
        cls.data_root = cls.root / "synthetic_data"
        rng = np.random.default_rng(42)
        for split, count in (("train", 24), ("test", 6)):
            for class_name, base in (("REAL", 30), ("FAKE", 210)):
                folder = cls.data_root / split / class_name
                folder.mkdir(parents=True)
                for index in range(count):
                    pixels = np.clip(base + rng.integers(-20, 21, size=(32, 32, 3)), 0, 255).astype(np.uint8)
                    Image.fromarray(pixels, mode="RGB").save(folder / f"{index:03d}.png")
        # Deliberately insert one train/train duplicate and one train/test overlap.
        (cls.data_root / "train/FAKE/duplicate.png").write_bytes(
            (cls.data_root / "train/FAKE/000.png").read_bytes())
        (cls.data_root / "test/REAL/train_copy.png").write_bytes(
            (cls.data_root / "train/REAL/000.png").read_bytes())
        cls.manifest_dir = cls.root / "manifest"
        cls.audit = prepare_manifest(cls.data_root, cls.manifest_dir, fixture=True)
        cls.manifest = cls.manifest_dir / "train_validation_manifest.csv"

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_manifest_removes_cross_split_duplicates_and_is_deterministic(self):
        rows = read_manifest(self.manifest, {"train", "validation"})
        test_rows = read_manifest(self.manifest_dir / "official_test_manifest.csv", {"test"})
        self.assertEqual(self.audit["excluded_training_counts"]["duplicate_training_pixels"], 1)
        self.assertEqual(self.audit["excluded_training_counts"]["matches_official_test"], 1)
        self.assertFalse({row["pixel_sha256"] for row in rows} &
                         {row["pixel_sha256"] for row in test_rows})
        self.assertEqual(len(rows), 47)
        other_dir = self.root / "manifest_again"
        prepare_manifest(self.data_root, other_dir, fixture=True)
        self.assertEqual(file_sha256(self.manifest),
                         file_sha256(other_dir / "train_validation_manifest.csv"))

    def test_transformations_are_distinct_and_keep_dimensions(self):
        with Image.open(self.data_root / "train/REAL/001.png") as source:
            arrays = {name: np.asarray(transform_image(source, name)) for name in VARIANTS}
        for array in arrays.values():
            self.assertEqual(array.shape, (32, 32, 3))
        for name in VARIANTS[1:]:
            self.assertFalse(np.array_equal(arrays["clean"], arrays[name]))

    def test_changed_image_is_rejected_after_audit(self):
        row = dict(read_manifest(self.manifest, {"train", "validation"})[0])
        row["pixel_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "content changed"):
            load_rgb_array([row], self.data_root)

    def test_iteration_limit_is_recorded_as_nonconvergence(self):
        from cifake.baseline import train_baseline

        run = train_baseline(self.data_root, self.manifest, self.root / "baseline_limit",
                             smoke=True, smoke_per_class=4, max_iter=1)
        self.assertFalse(run["converged"])
        self.assertEqual(run["n_iter"], 1)
        self.assertTrue(run["convergence_warnings"])

    def test_fixture_cannot_be_frozen_for_official_test(self):
        from cifake.evaluation import verify_final_selection

        selection_path = self.root / "invalid_selection.json"
        selection_path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Synthetic fixture"):
            verify_final_selection(selection_path, self.manifest,
                                   self.root / "baseline", self.root / "cnn")

    def test_prepare_cli_uses_configurable_dataset_path(self):
        cli_dir = self.root / "cli_manifest"
        completed = subprocess.run(
            [sys.executable, "-m", "cifake", "prepare", "--data-root", str(self.data_root),
             "--out", str(cli_dir), "--fixture"], capture_output=True, text=True,
            cwd=Path(__file__).resolve().parents[1], check=True)
        self.assertIn('"fixture": true', completed.stdout)
        self.assertIn("Audit RGB pixels", completed.stdout)
        self.assertEqual(file_sha256(self.manifest),
                         file_sha256(cli_dir / "train_validation_manifest.csv"))

    def test_eda_training_and_validation_smoke(self):
        from cifake.analysis import generate_eda, regenerate_sample_grid
        from cifake.baseline import train_baseline
        from cifake.cnn import train_cnn
        from cifake.evaluation import evaluate_models
        from cifake.inference import predict_image

        eda_dir = self.root / "eda"
        original_eda = generate_eda(self.data_root, self.manifest, eda_dir,
                                    smoke=True, sample_per_class=6)
        for name in ("class_distribution.png", "sample_grid.png", "rgb_histograms.png", "edge_strength.png"):
            self.assertTrue((eda_dir / name).is_file())
        corrected = regenerate_sample_grid(self.data_root, self.manifest, self.root / "corrected_grid",
                                           sample_per_class=6, original_grid=eda_dir / "sample_grid.png",
                                           smoke=True)
        self.assertEqual(corrected["displayed_paths"], original_eda["sample_grid_displayed_paths"])
        self.assertTrue((self.root / "corrected_grid/sample_grid_corrected.png").is_file())
        baseline_dir = self.root / "baseline"
        baseline = train_baseline(self.data_root, self.manifest, baseline_dir,
                                  smoke=True, smoke_per_class=4, progress=True)
        self.assertTrue(baseline["converged"])
        self.assertTrue((baseline_dir / "configuration.json").is_file())
        cnn_dir = self.root / "cnn"
        cnn = train_cnn(self.data_root, self.manifest, cnn_dir, smoke=True,
                        smoke_per_class=4, epochs=2, batch_size=4,
                        device_name="cpu", progress=True)
        self.assertEqual(baseline["manifest_sha256"], cnn["manifest_sha256"])
        self.assertEqual(cnn["epochs_completed"], 2)
        self.assertTrue((cnn_dir / "history.csv").is_file())
        self.assertTrue((cnn_dir / "configuration.json").is_file())
        self.assertTrue((cnn_dir / "training_curves.png").is_file())
        self.assertTrue((cnn_dir / "best_cnn.pt").is_file())
        validation_dir = self.root / "validation"
        results = evaluate_models(self.data_root, self.manifest, baseline_dir, cnn_dir,
                                  validation_dir, smoke=True, smoke_per_class=4,
                                  device_name="cpu", progress=True)
        self.assertEqual(results["samples"], 8)
        self.assertEqual(set(results["results"]), set(VARIANTS))
        self.assertTrue((validation_dir / "predictions.csv").is_file())
        self.assertTrue((validation_dir / "robustness_comparison.png").is_file())
        for variant in VARIANTS:
            for model in ("baseline", "cnn"):
                self.assertTrue((validation_dir / f"{model}_{variant}_confusion.png").is_file())
        for model_type, path in (("baseline", baseline_dir / "baseline.joblib"),
                                 ("cnn", cnn_dir / "best_cnn.pt")):
            prediction = predict_image(self.data_root / "test/FAKE/001.png", path,
                                       model_type, device_name="cpu")
            self.assertIn(prediction["predicted_class"], {"REAL", "FAKE"})
            self.assertGreaterEqual(prediction["fake_probability"], 0)
            self.assertLessEqual(prediction["fake_probability"], 1)
        with self.assertRaises(PermissionError):
            evaluate_models(self.data_root, self.manifest, baseline_dir, cnn_dir,
                            self.root / "blocked_test", split="test", smoke=True)
        with self.assertRaises(ValueError):
            evaluate_models(self.data_root, self.manifest, baseline_dir, cnn_dir,
                            self.root / "blocked_test", split="test", smoke=True,
                            allow_test_evaluation=True)
        print(f"Synthetic fixture smoke: baseline accuracy={baseline['validation_metrics']['accuracy']:.3f}, "
              f"CNN accuracy={cnn['validation_metrics']['accuracy']:.3f}; "
              "these are not CIFAKE results")

    def test_cnn_can_overfit_one_batch(self):
        import torch

        from cifake.cnn import CifakeCNN

        torch.manual_seed(42)
        torch.set_num_threads(2)
        images = torch.rand(8, 3, 32, 32)
        labels = torch.tensor([0, 1, 1, 0, 0, 1, 0, 1])
        model = CifakeCNN(dropout=0.0)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = torch.nn.CrossEntropyLoss()
        model.train()
        initial_loss = float(criterion(model(images), labels).item())
        for _ in range(30):
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        model.eval()
        final_loss = float(criterion(model(images), labels).item())
        self.assertLess(final_loss, initial_loss * 0.5)
        print(f"One-batch synthetic overfit: loss {initial_loss:.4f} -> {final_loss:.4f}")


if __name__ == "__main__":
    unittest.main()
