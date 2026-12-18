"""Analyze saved Step 03 probabilities and membership fields. No classifier is loaded."""

import argparse
import hashlib
import io
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..data_audit import write_json
from ..exports import check, digest
from ..release import TARGET, file_checksums, read_csv, read_json
from .evaluation import fold_scores
from .fixed_settings import source_record

CONFIG = "configs/training/subgroup_analysis.json"
PROTOCOL = "configs/training/final_evaluation.json"
STAGE = "05_subgroup_analysis"
COHORT = "data/mimiciv_3_1/preprocessed/updated_v1/cohort.csv"
FLAGS = {"abi_tbi": "TBI", "abi_subarachnoid": "SAH", "abi_intracerebral": "ICH",
         "abi_ischemic_stroke": "Ischemic stroke"}
FIELDS = ["age", "gender", "history_ckd", *FLAGS]
METRICS = ["prevalence", "average_precision", "auroc", "brier", "sensitivity", "specificity"]


def verified_source(root):
    """Bind analysis to the exact protocol and single prediction pass from Step 03."""
    config = read_json(root / CONFIG)
    plan = read_json(root / PROTOCOL)
    source = root / "experiments/03_final_evaluation/run_001"
    check(config["source_run"] == "03_final_evaluation/run_001"
          and digest(source / "manifest.json") == config["source_manifest_sha256"],
          "Final evaluation manifest changed")
    record = read_json(source / "manifest.json")
    selection = record["selection"]
    check(plan == record["config"] and record["test_prediction_passes"] == 1
          and record["test_patients"] == plan["expected_test_patients"]
          and record["data"]["variant"] == "updated_v1" and record["test_overlap"] == 0
          and selection["primary_model"] == "xgboost" and selection["trial"] == 35
          and selection["setting"] == "tuned" and not plan["recalibrate"],
          "Unexpected evaluation protocol or model")
    groups = plan["secondary_analyses"]["subgroups"]
    check(groups["age"] == ["<65", ">=65"] and groups["gender"] == ["M", "F"]
          and groups["history_ckd"] == ["documented", "no prior documentation"]
          and groups["overlapping_retrospective_flags"] == list(FLAGS), "Changed subgroup definitions")
    inputs = {**config, "groups": groups, "bootstrap": plan["bootstrap"],
              "threshold": selection["threshold"], "patients": record["test_patients"],
              "trial": selection["trial"], "protocol_sha256": digest(root / PROTOCOL),
              "predictions_sha256": record["file_checksums"]["test_predictions.csv"],
              "metrics_sha256": record["file_checksums"]["test_metrics.csv"]}
    return source, inputs


def verified_bytes(path, expected):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == expected, f"Checksum mismatch for {path.name}")
    return io.BytesIO(data)


def link_membership(predictions, cohort, patients, cutoff):
    """All subject IDs and individual observations stay in memory."""
    check(list(predictions) == ["subject_id", TARGET, "probability", "predicted_positive"]
          and len(predictions) == patients and predictions.subject_id.is_unique
          and predictions.notna().all().all() and set(predictions[TARGET]) == {0, 1}
          and predictions.probability.between(0, 1).all(), "Invalid saved prediction rows")
    check(predictions.predicted_positive.eq(predictions.probability.ge(cutoff)).all(),
          "Saved flags disagree with the frozen cutoff")
    check(cohort.subject_id.is_unique and cohort.subject_id.notna().all(),
          "Duplicate or missing patient key in cohort")
    rows = predictions.merge(cohort[["subject_id", *FIELDS]], on="subject_id",
                             validate="one_to_one", how="left", indicator=True)
    check(rows._merge.eq("both").all(), "Incomplete membership linkage")
    check(rows.gender.dropna().isin(["M", "F"]).all()
          and rows.age.dropna().gt(18).all()
          and all(rows[c].dropna().isin([0, 1]).all() for c in ["history_ckd", *FLAGS]),
          "Unexpected subgroup values")
    return rows.drop(columns=["subject_id", "_merge"])


def memberships(rows):
    """The first three dimensions partition observed values. ABI flags can overlap."""
    yield "Age", "Under 65", rows.age.lt(65)
    yield "Age", "65 or older", rows.age.ge(65)
    yield "Recorded sex", "Male", rows.gender.eq("M")
    yield "Recorded sex", "Female", rows.gender.eq("F")
    yield "CKD history", "Documented CKD", rows.history_ckd.eq(1)
    yield "CKD history", "No prior CKD record", rows.history_ckd.eq(0)
    for name, label in FLAGS.items():
        yield "ABI subtype", label, rows[name].eq(1)


def measure(y, p, flag):
    """Use the stored flags. Require both outcome classes for discrimination."""
    if len(y) == 0:
        return dict.fromkeys(METRICS, np.nan)
    cases = y == 1
    if cases.any() and (~cases).any():
        scores = fold_scores(y, p)
    else:
        scores = {"average_precision": np.nan, "auroc": np.nan, "brier": np.mean((p - y) ** 2)}
    return {"prevalence": y.mean(), **scores,
            "sensitivity": flag[cases].mean() if cases.any() else np.nan,
            "specificity": (flag[~cases] == 0).mean() if (~cases).any() else np.nan}


def arrays(rows):
    return (rows[TARGET].to_numpy(dtype=int), rows.probability.to_numpy(dtype=float),
            rows.predicted_positive.to_numpy(dtype=int))


def bootstrap_group(rows, rng, iterations):
    """Resample patients within each group, retaining all estimable metrics per draw."""
    y, p, flag = arrays(rows)
    estimates = measure(y, p, flag)
    samples = []
    if len(y):
        for _ in range(iterations):
            ix = rng.integers(len(y), size=len(y))
            samples.append(measure(y[ix], p[ix], flag[ix]))
    draws = pd.DataFrame(samples, columns=METRICS, dtype=float)
    intervals = []
    for metric, estimate in estimates.items():
        valid = draws[metric].dropna()
        lo, hi = valid.quantile([0.025, 0.975]) if len(valid) else (np.nan, np.nan)
        intervals.append({"metric": metric, "estimate": estimate, "lower_95": lo, "upper_95": hi,
                          "valid_draws": len(valid)})
    return estimates, intervals


def analyze(rows, bootstrap):
    check(bootstrap["method"] == "patient percentile 95%" and bootstrap["iterations"] > 0,
          "Unexpected bootstrap configuration")
    rng = np.random.default_rng(bootstrap["seed"])
    scores, intervals = [], []
    for dimension, label, members in memberships(rows):
        part = rows.loc[members.fillna(False)]
        keys = {"dimension": dimension, "subgroup": label}
        estimates, bounds = bootstrap_group(part, rng, bootstrap["iterations"])
        scores.append({**keys, "patients": len(part), "cases": int(part[TARGET].sum()), **estimates})
        intervals.extend({**keys, **b} for b in bounds)
        print(f"{dimension} · {label} · {len(part)} patients", flush=True)
    flags = rows[list(FLAGS)]
    complete = flags.notna().all(axis=1)
    counts = flags.loc[complete].sum(axis=1)
    membership = {"missing_by_field": rows[FIELDS].isna().sum().to_dict(),
                  "incomplete_abi": int((~complete).sum()), "no_selected_flag": int(counts.eq(0).sum()),
                  "one_selected_flag": int(counts.eq(1).sum()), "multiple_flags": int(counts.gt(1).sum())}
    return pd.DataFrame(scores), pd.DataFrame(intervals), membership


def run_subgroups(root, run_id, *, reuse=False):
    root = Path(root)
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id), "Invalid run ID")
    out = root / "experiments" / STAGE / run_id
    if out.exists() and not reuse:
        raise FileExistsError("Choose a new run ID to preserve existing results")
    source, settings = verified_source(root)
    inputs = {"stage": STAGE, "run_id": run_id, **settings}
    if out.exists():
        record = read_json(out / "manifest.json")
        check(all(record[k] == v for k, v in inputs.items()), "Subgroup inputs changed")
        check(file_checksums(out) == record["file_checksums"], "Saved subgroup checksum changed")
        print(f"Verified {STAGE}/{run_id} · aggregate files only")
        return out

    predictions = read_csv(verified_bytes(source / "test_predictions.csv", inputs["predictions_sha256"]))
    cohort = pd.read_csv(verified_bytes(root / COHORT, inputs["cohort_sha256"]),
                         usecols=["subject_id", *FIELDS])
    rows = link_membership(predictions, cohort, inputs["patients"], inputs["threshold"])
    overall = measure(*arrays(rows))
    reference = read_csv(verified_bytes(source / "test_metrics.csv", inputs["metrics_sha256"]))
    expected = reference.set_index("metric").loc[METRICS, "estimate"]
    np.testing.assert_allclose([overall[m] for m in METRICS], expected, atol=1e-14, rtol=0)
    provenance = source_record()
    scores, intervals, membership = analyze(rows, settings["bootstrap"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".subgroups-") as tmp:
        work = Path(tmp)
        scores.to_csv(work / "subgroups.csv", index=False)
        intervals.to_csv(work / "intervals.csv", index=False)
        write_json(work / "membership.json", membership)
        write_json(work / "manifest.json", {
            **inputs, **provenance, "created_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn")},
            "overall": overall, "cases": int(rows[TARGET].sum()), "fits": 0, "prediction_passes": 0,
            "resampling": "Within subgroup, fixed size, paired patient rows, valid draws per metric",
            "file_checksums": file_checksums(work),
        })
        out.mkdir()
        work.replace(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    out = run_subgroups(Path.cwd(), args.run_id, reuse=args.reuse)
    print(read_csv(out / "subgroups.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
