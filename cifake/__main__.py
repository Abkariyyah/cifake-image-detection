"""Command-line entry point for CIFAKE experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _path(value: str) -> Path:
    return Path(value).expanduser()


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAKE training and evaluation pipeline")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Audit data and create fixed manifests")
    prepare.add_argument("--data-root", type=_path, required=True)
    prepare.add_argument("--out", type=_path, required=True)
    prepare.add_argument("--fixture", action="store_true", help="Allow small synthetic fixtures only")

    eda = commands.add_parser("eda", help="Create training-only EDA figures")
    eda.add_argument("--data-root", type=_path, required=True)
    eda.add_argument("--manifest", type=_path, required=True)
    eda.add_argument("--out", type=_path, required=True)
    eda.add_argument("--smoke", action="store_true")
    eda.add_argument("--sample-per-class", type=int, default=1000)

    grid = commands.add_parser("eda-grid", help="Regenerate only the EDA sample grid with corrected spacing")
    grid.add_argument("--data-root", type=_path, required=True)
    grid.add_argument("--manifest", type=_path, required=True)
    grid.add_argument("--out", type=_path, required=True)
    grid.add_argument("--original-grid", type=_path)
    grid.add_argument("--sample-per-class", type=int, default=1000)

    baseline = commands.add_parser("train-baseline", help="Train L2 logistic regression")
    baseline.add_argument("--data-root", type=_path, required=True)
    baseline.add_argument("--manifest", type=_path, required=True)
    baseline.add_argument("--out", type=_path, required=True)
    baseline.add_argument("--smoke", action="store_true")
    baseline.add_argument("--smoke-per-class", type=int, default=8)
    baseline.add_argument("--max-iter", type=int, default=1000)

    cnn = commands.add_parser("train-cnn", help="Train the two-block CNN")
    cnn.add_argument("--data-root", type=_path, required=True)
    cnn.add_argument("--manifest", type=_path, required=True)
    cnn.add_argument("--out", type=_path, required=True)
    cnn.add_argument("--smoke", action="store_true")
    cnn.add_argument("--smoke-per-class", type=int, default=8)
    cnn.add_argument("--epochs", type=int, default=15)
    cnn.add_argument("--batch-size", type=int, default=128)
    cnn.add_argument("--learning-rate", type=float, default=0.001)
    cnn.add_argument("--patience", type=int, default=3)
    cnn.add_argument("--dropout", type=float, default=0.5)
    cnn.add_argument("--num-workers", type=int, default=0)
    cnn.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")

    evaluate = commands.add_parser("evaluate", help="Evaluate both frozen model files")
    evaluate.add_argument("--data-root", type=_path, required=True)
    evaluate.add_argument("--manifest", type=_path, required=True)
    evaluate.add_argument("--baseline-dir", type=_path, required=True)
    evaluate.add_argument("--cnn-dir", type=_path, required=True)
    evaluate.add_argument("--out", type=_path, required=True)
    evaluate.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluate.add_argument("--allow-test-evaluation", action="store_true")
    evaluate.add_argument("--final-selection", type=_path)
    evaluate.add_argument("--smoke", action="store_true")
    evaluate.add_argument("--smoke-per-class", type=int, default=8)
    evaluate.add_argument("--batch-size", type=int, default=128)
    evaluate.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")

    selection = commands.add_parser("verify-selection", help="Check frozen model and validation hashes")
    selection.add_argument("--manifest", type=_path, required=True)
    selection.add_argument("--baseline-dir", type=_path, required=True)
    selection.add_argument("--cnn-dir", type=_path, required=True)
    selection.add_argument("--final-selection", type=_path, required=True)

    infer = commands.add_parser("infer", help="Classify one new image")
    infer.add_argument("--image", type=_path, required=True)
    infer.add_argument("--model", type=_path, required=True)
    infer.add_argument("--model-type", choices=("baseline", "cnn"), required=True)
    infer.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")

    args = parser.parse_args()
    if args.command == "prepare":
        from .data import prepare_manifest

        result = prepare_manifest(args.data_root, args.out, fixture=args.fixture, progress=True)
    elif args.command == "eda":
        from .analysis import generate_eda

        result = generate_eda(args.data_root, args.manifest, args.out,
                              smoke=args.smoke, sample_per_class=args.sample_per_class)
    elif args.command == "eda-grid":
        from .analysis import regenerate_sample_grid

        result = regenerate_sample_grid(args.data_root, args.manifest, args.out,
                                        sample_per_class=args.sample_per_class,
                                        original_grid=args.original_grid)
    elif args.command == "train-baseline":
        from .baseline import train_baseline

        result = train_baseline(args.data_root, args.manifest, args.out,
                                smoke=args.smoke, smoke_per_class=args.smoke_per_class,
                                max_iter=args.max_iter, progress=True)
    elif args.command == "train-cnn":
        from .cnn import train_cnn

        result = train_cnn(args.data_root, args.manifest, args.out,
                           smoke=args.smoke, smoke_per_class=args.smoke_per_class,
                           epochs=args.epochs, batch_size=args.batch_size,
                           learning_rate=args.learning_rate, patience=args.patience,
                           dropout=args.dropout, device_name=args.device, progress=True,
                           num_workers=args.num_workers)
    elif args.command == "evaluate":
        from .evaluation import evaluate_models

        result = evaluate_models(args.data_root, args.manifest, args.baseline_dir,
                                 args.cnn_dir, args.out, split=args.split,
                                 smoke=args.smoke, smoke_per_class=args.smoke_per_class,
                                 allow_test_evaluation=args.allow_test_evaluation,
                                 batch_size=args.batch_size, device_name=args.device,
                                 progress=True, final_selection=args.final_selection)
    elif args.command == "verify-selection":
        from .evaluation import verify_final_selection

        result = verify_final_selection(args.final_selection, args.manifest,
                                        args.baseline_dir, args.cnn_dir)
    else:
        from .inference import predict_image

        result = predict_image(args.image, args.model, args.model_type, args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
