"""Recompute labels/flowchart from a prepared directory's saved events under new label rules.

Features are copied unchanged (they depend only on hour-24 data), so label-policy
changes and sensitivity analyses need no 4 GB re-extraction. Only keys that do not
change extraction may be overridden.

Example:
  .venv/bin/python scripts/relabel.py --prepared artifacts/mimic_v4_preprocessed_20261124 \
      --output artifacts/mimic_v4b_observed_baseline --set baseline_requirement=observed_aki_only
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from abi_aki.config import validate_config
from abi_aki.data_audit import write_json
from abi_aki.labels import build_labels
from abi_aki.prepare import flowchart
from abi_aki.readiness import assess_training_data

# Keys that only affect labelling (safe to change without re-extracting events).
LABEL_ONLY_KEYS = {"urine_max_gap_hours", "urine_first_record_policy", "baseline_urine_policy", "creatinine_reference_policy",
                   "negative_urine_policy", "urine_label_timing", "creatinine_max_gap_hours", "creatinine_endpoint_freshness_hours",
                   "early_aki_scope", "outcome_followup", "uo_outcome_window", "training_baseline", "baseline_requirement",
                   "aki_criteria", "outcome_min_stage", "outcome_design"}
TIME_COLUMNS = ["intime", "outtime", "admittime", "dischtime", "deathtime", "edregtime", "charttime", "storetime", "starttime", "endtime"]


def read_timed(path):
    frame = pd.read_csv(path, low_memory=False)
    for column in TIME_COLUMNS:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], format="mixed", errors="coerce")
    return frame


def parse_value(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Label-only config override (JSON value)")
    args = parser.parse_args(argv)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose a new, empty output directory")
    config = json.loads((args.prepared / "config.json").read_text())
    defaults = json.loads((Path(__file__).resolve().parents[1] / "abi_aki/default_config.json").read_text())
    for key, value in defaults.items():
        config.setdefault(key, value)  # keys introduced after the source extraction
    for item in args.set:
        key, value = item.split("=", 1)
        if key not in LABEL_ONLY_KEYS:
            raise ValueError(f"{key} changes extraction or features; rerun preprocess.py instead")
        config[key] = parse_value(value)
    validate_config(config)
    cohort = read_timed(args.prepared / "cohort.csv")
    events = {name: read_timed(args.prepared / "events" / f"{name}.csv.gz") for name in ["numeric", "urine", "rrt"]}
    labels = build_labels(cohort, events, config)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in args.prepared.iterdir():
        if path.name in {"labels.csv", "config.json", "flowchart.json", "training_readiness.json", "status.json", "cohort_flow.json"}:
            continue
        target = args.output / path.name
        if path.is_dir():
            target.symlink_to(path.resolve(), target_is_directory=True)
        else:
            shutil.copy2(path, target)
    features = pd.read_csv(args.prepared / "features.csv")
    labels.to_csv(args.output / "labels.csv", index=False)
    write_json(args.output / "config.json", config)
    flow = json.loads((args.prepared / "cohort_flow.json").read_text())
    _, readiness = assess_training_data(features, labels, config["training_baseline"])
    flow.update(label_status_counts={str(k): int(v) for k, v in labels.label_status.value_counts().items()},
                supervised_patients=readiness["supervised_patients"], supervised_class_counts=readiness["supervised_class_counts"],
                relabeled_from=str(args.prepared.resolve()), overrides=args.set)
    write_json(args.output / "cohort_flow.json", flow)
    chart = flowchart(flow, features, labels)
    write_json(args.output / "flowchart.json", chart)
    write_json(args.output / "training_readiness.json", readiness)
    write_json(args.output / "status.json", {"status": "prepared", "training_ready": readiness["training_ready"],
                                             "real_training_completed": False, "relabeled": True})
    print(json.dumps({k: chart[k] for k in ["included", "aki_group", "non_aki_group", "consistency_check"]}))


if __name__ == "__main__":
    main()
