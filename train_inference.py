"""Read preprocessed data, train/save/infer; --trained-model loads without fitting."""

import argparse
import json
import shutil
from pathlib import Path

from abi_aki.config import load_config
from abi_aki.data_audit import write_json
from abi_aki.modeling import infer, train
from abi_aki.readiness import TrainingDataError, read_training_data
from abi_aki.storage import prepared_metadata_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="Directory produced by preprocess.py")
    parser.add_argument("--output-dir", type=Path, help="New output directory; required except with --check-data")
    parser.add_argument("--check-data", action="store_true", help="Read-only cohort/class-count check; exits 2 if not trainable, never fits a model")
    parser.add_argument("--model-output", type=Path, help="Save selected trained model here (default: OUTPUT/selected_model.joblib)")
    parser.add_argument("--trained-model", type=Path, help="Existing model path: inference ONLY; never trains or overwrites the model")
    parser.add_argument("--feature-set", choices=["baseline", "advanced", "both"], help="baseline=static; advanced=static+0-24h dynamics; default both for training, saved set for inference")
    parser.add_argument("--config", help="Optional JSON training-setting overrides")
    parser.add_argument("--quick", action="store_true", help="Small search for software smoke testing")
    parser.add_argument("--analyze", action="store_true", help="After training, generate evaluation and SHAP reports")
    args = parser.parse_args(argv)
    if args.check_data:
        if any([args.output_dir, args.model_output, args.trained_model, args.feature_set, args.config, args.quick, args.analyze]):
            parser.error("--check-data only accepts --data-dir; omit execution options")
        _, report = read_training_data(args.data_dir)
        print(json.dumps(report, indent=2))
        if not report["training_ready"]:
            raise SystemExit(2)
        return
    if args.output_dir is None:
        parser.error("--output-dir is required for training or inference")
    if args.trained_model and (args.model_output or args.quick or args.config or args.analyze):
        parser.error("--trained-model is inference-only; omit training/model-output/analysis options")
    if args.trained_model and args.feature_set == "both":
        parser.error("One saved model uses one feature set; omit --feature-set or specify its saved baseline/advanced set")
    feature_path = args.data_dir / "features.csv"
    if not feature_path.is_file():
        raise FileNotFoundError(f"Missing {feature_path}; complete preprocess.py first")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Choose an empty output directory to preserve previous results")
    if args.trained_model:
        if not args.trained_model.is_file():
            raise FileNotFoundError(f"Trained model not found: {args.trained_model}; no training was started")
        model_path = args.trained_model
        mode = "inference_only"
    else:
        config = load_config(prepared_metadata_path(args.data_dir, "config.json"))
        if args.config:
            # Merge only explicit overrides; keep extraction provenance/synthetic marker.
            config.update(json.loads(Path(args.config).read_text()))
        if args.feature_set:
            config["feature_sets"] = ["baseline", "advanced"] if args.feature_set == "both" else [args.feature_set]
        model_path = args.model_output or args.output_dir / "selected_model.joblib"
        if model_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing model {model_path}")
        try:
            train(args.data_dir, args.output_dir, config, args.quick)
        except TrainingDataError as exc:
            parser.exit(2, f"{exc}\n")
        default_model = args.output_dir / "selected_model.joblib"
        if model_path.resolve() != default_model.resolve():
            if model_path.exists():
                raise FileExistsError(f"Requested model destination collides with a generated run artifact: {model_path}")
            model_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(default_model, model_path)
        mode = "train_and_inference"
    requested_set = args.feature_set if args.trained_model else None
    predictions = infer(model_path, feature_path, args.output_dir / "inference.csv", feature_set=requested_set)
    if args.analyze:
        from abi_aki.analysis import analyze
        analyze(args.data_dir, args.output_dir, args.output_dir / "analysis")
    write_json(args.output_dir / "execution.json", {"mode": mode, "data_dir": str(args.data_dir.resolve()),
        "model_path": str(model_path.resolve()), "predicted_rows": int(predictions.probability_aki.notna().sum()),
        "skipped_rows": int(predictions.probability_aki.isna().sum()), "training_executed": mode == "train_and_inference",
        "feature_set": predictions.feature_set.iloc[0]})
    print(f"{mode}: model={model_path.resolve()}, predictions={args.output_dir.resolve() / 'inference.csv'}")


if __name__ == "__main__":
    main()
