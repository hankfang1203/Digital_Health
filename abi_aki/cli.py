"""Command line interface; real-data failures never fall back to synthetic data."""

import argparse
import json
from pathlib import Path

from .config import load_config, require_data_root, resolve_data_root
from .data_audit import inspect_dataset, write_json
from .storage import prepared_metadata_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="ABI-AKI research pipeline: 0-24h -> (24h,168h]")
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--config")
    audit.add_argument("--data-root", help="MIMIC-IV 2.2 directory (default: $ABI_AKI_DATA_ROOT, else config)")
    audit.add_argument("--output", default="reports/data_status.json")
    audit.add_argument("--headers-only", action="store_true", help="Quick inventory; files remain unverified")
    prep = sub.add_parser("prepare")
    prep.add_argument("--config")
    prep.add_argument("--data-root", help="MIMIC-IV 2.2 directory (default: $ABI_AKI_DATA_ROOT, else config)")
    prep.add_argument("--output", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--config")
    fit.add_argument("--prepared", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--quick", action="store_true")
    predict = sub.add_parser("infer")
    predict.add_argument("--model", required=True)
    predict.add_argument("--features", required=True)
    predict.add_argument("--output", required=True)
    analysis = sub.add_parser("analyze")
    analysis.add_argument("--prepared", required=True)
    analysis.add_argument("--run", required=True)
    analysis.add_argument("--output", required=True)
    analysis.add_argument("--bootstrap", type=int)
    demo = sub.add_parser("demo")
    demo.add_argument("--output", required=True)
    demo.add_argument("--patients", type=int, default=180)
    args = parser.parse_args(argv)
    if args.command == "audit":
        config = resolve_data_root(load_config(args.config), args.data_root)
        require_data_root(config["data_root"])
        report = inspect_dataset(config["data_root"], verify=not args.headers_only)
        write_json(args.output, report)
        print(report["pipeline_status"])
    elif args.command == "prepare":
        from .prepare import prepare
        config = resolve_data_root(load_config(args.config), args.data_root)
        require_data_root(config["data_root"])
        complete = prepare(config, args.output)
        print("prepared" if complete else "skipped; see status.json")
    elif args.command == "train":
        from .modeling import train
        config = load_config(args.config or prepared_metadata_path(args.prepared, "config.json"))
        result = train(args.prepared, args.output, config, args.quick)
        print("selected:", result["selected_experiment"])
    elif args.command == "infer":
        from .modeling import infer
        print("predicted rows:", len(infer(args.model, args.features, args.output)))
    elif args.command == "analyze":
        from .analysis import analyze
        print(json.dumps(analyze(args.prepared, args.run, args.output, args.bootstrap), ensure_ascii=False))
    elif args.command == "demo":
        from .synthetic import make_demo
        from .prepare import prepare
        from .modeling import train, infer
        from .analysis import analyze
        out = Path(args.output).resolve()
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("Demo output must be empty")
        config = load_config()
        config.update(data_root=str(out / "synthetic_raw"), synthetic=True, cv_folds=3, bootstrap_iterations=50)
        make_demo(out / "synthetic_raw", args.patients, config["seed"])
        assert prepare(config, out / "prepared")
        train(out / "prepared", out / "run", config, quick=True)
        infer(out / "run/selected_model.joblib", out / "prepared/features.csv", out / "inference.csv")
        analyze(out / "prepared", out / "run", out / "analysis")
        print("SYNTHETIC end-to-end demo completed:", out)


if __name__ == "__main__":
    main()
