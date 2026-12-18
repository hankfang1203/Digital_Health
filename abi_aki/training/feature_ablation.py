"""Refit the six prespecified feature sets on the original development folds."""

import argparse
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from ..cv_folds import N_FOLDS
from ..data_audit import write_json
from ..exports import IDS, check, digest
from ..features import feature_groups
from ..preprocessing import TabularPreprocessor
from ..release import TARGET, file_checksums, read_csv, read_json
from .cross_validation import fit_predict, save_and_verify
from .data_loader import Development
from .evaluation import SCORES, fold_scores, validate_oof
from .fixed_settings import source_record
from .models import build_model

CONFIG = "configs/training/final_evaluation.json"
STAGE = "04_feature_ablation"
LABELS = {"A": "Full Advanced", "B": "Static Baseline", "C": "No creatinine",
          "D": "No urine output", "E": "Neither creatinine nor urine output", "F": "No treatments"}


def feature_sets(plan):
    """Each removal starts from A. Keep the original order for column sampling."""
    groups = feature_groups()
    full = groups["advanced"]
    drops = {k: set(plan[f"{k}_remove"]) for k in "CDF"}
    check(plan["E_remove"] == "Union of C and D", "Unexpected definition of E")
    drops["E"] = drops["C"] | drops["D"]
    check([len(drops[k]) for k in "CDEF"] == [6, 2, 8, 5]
          and drops["E"].isdisjoint(drops["F"])
          and (drops["E"] | drops["F"]) <= set(groups["dynamic_only"]),
          "Unknown or overlapping ablation groups")
    return {"A": full, "B": groups["baseline"],
            **{k: [c for c in full if c not in drops[k]] for k in "CDEF"}}


def saved_development(releases, data):
    """Use the checksummed CV assignments directly, without the all-patient split file."""
    release = releases / "v1"
    folder = releases / "cv/v1/updated_v1"
    check((data["dataset_version"], data["release"], data["variant"]) == ("3.1", "v1", "updated_v1")
          and data["test_overlap"] == 0, "Unexpected development cohort")
    check(digest(release / "manifest.json") == data["release_manifest_sha256"]
          and digest(folder / "fold_assignments.csv") == data["fold_assignments_sha256"],
          "Release or saved fold assignments changed")
    manifest = read_json(release / "manifest.json")
    parts = []
    for split in ("train", "validation"):
        name = f"updated_v1/split/{split}.csv"
        check(digest(release / name) == manifest["file_checksums"][name], "Development split changed")
        parts.append(read_csv(release / name))
    rows = pd.concat(parts).sort_values("subject_id").reset_index(drop=True)
    assigned = read_csv(folder / "fold_assignments.csv")
    folds = assigned.validation_fold
    predictors = feature_groups()["advanced"]
    check(list(rows) == [*IDS, *predictors, TARGET] and rows[IDS].equals(assigned[IDS])
          and rows.subject_id.is_unique and rows.stay_id.is_unique
          and set(folds) == set(range(1, N_FOLDS + 1))
          and len(rows) == data["n_development"] and rows[TARGET].sum() == data["n_positive"],
          "Development rows disagree with the original folds")
    return Development(rows, folds, predictors, folder, manifest["missing_fraction_limit"], data)


def verified_inputs(root):
    """Read only the protocol, selection, tuning reference and development inputs."""
    config = read_json(root / CONFIG)
    check(config["selection_run"] == "02_tuning_and_selection/run_002", "Wrong selection run")
    selected = root / "experiments" / config["selection_run"]
    check(digest(selected / "manifest.json") == config["selection_manifest_sha256"]
          and digest(selected / "selection.json") == config["selection_sha256"],
          "Selection or manifest changed")
    choice = read_json(selected / "selection.json")
    record = read_json(selected / "manifest.json")
    source = root / "experiments/02_tuning/run_001"
    check(choice["source_run"] == "02_tuning/run_001"
          and digest(source / "manifest.json") == record["tuning_manifest_sha256"],
          "Unexpected tuning source")
    tuned = read_json(source / "manifest.json")
    for name in ("best_params.json", "xgboost/fold_metrics.csv", "xgboost/oof_predictions.csv"):
        check(digest(source / name) == tuned["file_checksums"][name], f"Changed reference {name}")
    check((choice["primary_model"], choice["setting"], choice["feature_set"]) ==
          ("xgboost", "tuned", "advanced") and choice["trial"] == tuned["best_trials"]["xgboost"] == 35
          and choice["params"] == read_json(source / "best_params.json")["xgboost"]
          and all(choice[k] == tuned["fixed_config"][k] for k in ("seed", "threads"))
          and choice["data"] == record["data"] == tuned["data"]
          and choice["oof_sha256"] == tuned["file_checksums"]["xgboost/oof_predictions.csv"],
          "Frozen XGBoost trial 35 disagrees with tuning")
    dev = saved_development(root / "data/mimiciv_3_1/releases", choice["data"])
    oof = read_csv(source / "xgboost/oof_predictions.csv")
    validate_oof(oof, dev.rows[["subject_id", TARGET]].assign(fold=dev.folds), ["probability"])
    scores = read_csv(source / "xgboost/fold_metrics.csv")
    plan = config["secondary_analyses"]["ablation"]
    inputs = {"protocol_sha256": digest(root / CONFIG), "ablation": plan,
              "selection_run": config["selection_run"], "selection_sha256": config["selection_sha256"],
              "tuning_manifest_sha256": record["tuning_manifest_sha256"],
              **{k: choice[k] for k in ("primary_model", "source_run", "trial", "params", "seed",
                                        "threads", "oof_sha256", "data")}}
    return inputs, dev, oof, scores


def fit_variant(key, predictors, folds, expected, settings, folder):
    """Fit on raw subsets and check every surviving column against the verified full fold."""
    rows, scores, inventory = [], [], {}
    for number, parts, full, tables in folds:
        train, val = parts["train"], parts["validation"]
        processor = TabularPreprocessor(full.missing_limit).fit(train[predictors])
        names = processor.get_feature_names_out().tolist()
        excluded = set(full.feature_names_in_) - set(predictors)
        check(processor.kept_ == [c for c in full.kept_ if c not in excluded]
              and names == [n for n in full.get_feature_names_out()
                            if n.removesuffix("__missing") not in excluded],
              "Unexpected retained features or missingness flags")
        inputs = {}
        for split, raw in parts.items():
            inputs[split] = processor.transform(raw[predictors])
            np.testing.assert_allclose(inputs[split], tables[split][names].to_numpy(),
                                       atol=1e-12, rtol=1e-12)
        model = build_model("xgboost", settings["params"], settings["seed"], settings["threads"])
        p = fit_predict(model, inputs, train[TARGET])
        save_and_verify(model, processor, parts, predictors, folder / "models" / f"fold_{number}.joblib", p)
        rows.append(val[["subject_id", TARGET]].assign(fold=number, probability=p))
        inventory[number] = {"kept": processor.kept_, "columns": names}
        scores.append({"variant": key, "fold": number, "train_n": len(train), "validation_n": len(val),
                       "positive_n": int(val[TARGET].sum()), "candidates": len(predictors),
                       "retained": len(processor.kept_), "inputs": len(names), **fold_scores(val[TARGET], p)})
    oof = pd.concat(rows).sort_values("subject_id").reset_index(drop=True)
    oof = oof[["subject_id", "fold", TARGET, "probability"]]
    validate_oof(oof, expected, ["probability"])
    oof.to_csv(folder / "oof_predictions.csv", index=False)
    pd.testing.assert_frame_equal(oof, read_csv(folder / "oof_predictions.csv"), check_exact=True)
    write_json(folder / "features.json", {"predictors": predictors, "folds": inventory})
    scores = pd.DataFrame(scores)
    scores.to_csv(folder / "fold_metrics.csv", index=False)
    return scores, oof


def paired_results(scores):
    """Pair by fold ID before aggregation. Positive Brier changes indicate more error."""
    grid = pd.MultiIndex.from_product([LABELS, range(1, N_FOLDS + 1)], names=["variant", "fold"])
    table = scores.set_index(["variant", "fold"], verify_integrity=True)[SCORES].sort_index()
    check(table.index.equals(grid) and np.isfinite(table.to_numpy()).all(), "Incomplete fold grid")
    contrasts = table.drop("A", level="variant").sub(table.loc["A"], level="fold")

    def summarize(frame):
        result = frame.groupby(level="variant").agg(["mean", "std"])
        result.columns = ["_".join(pair) for pair in result.columns]
        return result

    return summarize(table), contrasts, summarize(contrasts)


def run_ablation(root, run_id, *, reuse=False):
    root = Path(root)
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id), "Invalid run ID")
    out = root / "experiments" / STAGE / run_id
    if out.exists() and not reuse:
        raise FileExistsError("Choose a new run ID to preserve the saved ablation")
    settings, dev, reference, original_scores = verified_inputs(root)
    groups = feature_sets(settings["ablation"])
    inputs = {"stage": STAGE, "run_id": run_id, **settings, "feature_sets": groups}
    if out.exists():
        record = read_json(out / "manifest.json")
        check(all(record[k] == v for k, v in inputs.items()), "Ablation inputs changed")
        actual = file_checksums(out)
        check(all(actual.get(k) == v for k, v in record["file_checksums"].items()),
              "Saved ablation file missing or checksum changed")
        print(f"Verified {STAGE}/{run_id} · no refits")
        return out

    start = perf_counter()
    provenance = source_record()
    folds = list(dev.iter_folds())
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".ablation-") as tmp:
        work = Path(tmp)
        results = []
        for key, predictors in groups.items():
            scores, oof = fit_variant(key, predictors, folds, reference, settings, work / key)
            if key == "A":
                check(oof.equals(reference), "A failed exact trial 35 prediction replay")
                cols = ["fold", "train_n", "validation_n", "positive_n", "inputs", *SCORES]
                check(scores[cols].equals(original_scores[cols]), "A failed exact trial 35 score replay")
                print(f"A matched all {len(oof):,} trial 35 probabilities and fold scores.", flush=True)
            results.append(scores)
            print(f"{key} · {LABELS[key]} · {len(scores)} fitted pipelines verified", flush=True)
        all_scores = pd.concat(results, ignore_index=True)
        summary, paired, changes = paired_results(all_scores)
        all_scores.to_csv(work / "fold_metrics.csv", index=False)
        summary.to_csv(work / "summary_metrics.csv")
        paired.to_csv(work / "paired_fold_deltas.csv")
        changes.to_csv(work / "paired_summary.csv")
        packages = ("numpy", "pandas", "scikit-learn", "scipy", "xgboost", "joblib")
        write_json(work / "manifest.json", {
            **inputs, **provenance, "created_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "packages": {p: version(p) for p in packages},
            "fits": len(all_scores), "oof_rows_per_variant": len(reference), "exact_reference_match": True,
            "scope": "Development folds only. Original urine timing limitation applies.",
            "analysis": "Variant minus A per fold. Equal-weight means and sample SD.",
            "thresholds": None, "seconds": perf_counter() - start, "file_checksums": file_checksums(work),
        })
        out.mkdir()
        work.replace(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reuse", action="store_true", help="Verify an existing run if present")
    args = parser.parse_args()
    out = run_ablation(Path.cwd(), args.run_id, reuse=args.reuse)
    for name in ("summary_metrics.csv", "paired_summary.csv"):
        print(name, (out / name).read_text(), sep="\n")


if __name__ == "__main__":
    main()
