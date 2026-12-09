"""phipsurv-score fit/predict, using the existing phipsurv YAML and loaders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from phipsurv.io.data_handler import Config
from phipsurv.score.reference import export_phipsurv_validation
from phipsurv.score.run import fit_run, predict_new


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Train or apply a PhIP-Seq Cox antigen score")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit", help="Nested validation, frozen fits, external tests and plots")
    train.add_argument("-c", "--config", required=True, type=Path)
    train.add_argument("--out", type=Path, help="Override survival.score.output_dir")
    train.add_argument("--repeats", type=int, help="Outer CV repetitions")
    predict = commands.add_parser("predict", help="Score a new, unlabelled cohort")
    predict.add_argument("-c", "--config", required=True, type=Path)
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--data-input", type=Path, required=True)
    predict.add_argument("--data-input-mode", choices=("matrix", "sample-files"))
    predict.add_argument("--clinical-metadata", type=Path)
    predict.add_argument("--out", type=Path, required=True)
    reference = commands.add_parser("export-phipsurv", help="Export an original external validation result for comparison")
    reference.add_argument("--validation-joblib", type=Path, required=True)
    reference.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "fit":
        summary = fit_run(Config(args.config), args.out, args.repeats)
        print(json.dumps(summary, indent=2))
    elif args.command == "predict":
        scored = predict_new(args.config, args.model, args.data_input,
                             args.out, args.clinical_metadata,
                             args.data_input_mode)
        print(f"Scored {len(scored)} samples in {args.out}")
    else:
        result = export_phipsurv_validation(args.validation_joblib, args.out)
        print(f"Exported {len(result)} frozen phipsurv external scores to {args.out}")


if __name__ == "__main__":
    main()
