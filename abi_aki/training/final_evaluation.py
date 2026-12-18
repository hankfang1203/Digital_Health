"""Single held-out evaluation. Default mode only verifies the saved result."""

import argparse
import hashlib
import io
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ..data_audit import write_json
from ..exports import IDS, check, digest
from ..modeling import choose_threshold
from ..preprocessing import TabularPreprocessor
from ..release import TARGET, feature_metadata, file_checksums, read_csv, read_json
from .data_loader import load_development
from .evaluation import validate_oof
from .final_report import save_report
from .fixed_settings import source_record
from .models import build_model

CONFIG = "configs/training/final_evaluation.json"
STAGE = "03_final_evaluation"
RUN_ID = "run_001"
PREDICTIONS = "test_predictions.csv"


def verify_selection(root, config):
    """Bind the reviewed decision to the development release and Optuna artifacts."""
    folder = root / "experiments" / config["selection_run"]
    check(digest(folder / "manifest.json") == config["selection_manifest_sha256"]
          and digest(folder / "selection.json") == config["selection_sha256"],
          "Selected run or frozen decision changed")
    record = read_json(folder / "manifest.json")
    choice = read_json(folder / "selection.json")
    check(choice["primary_model"] == "xgboost" and choice["setting"] == "tuned"
          and choice["feature_set"] == "advanced" and choice["trial"] == 35
          and config["recalibrate"] is False, "Expected unmodified XGBoost trial 35")
    check(record["post_hoc_decision"] == choice["post_hoc_decision"]
          == read_json(root / "configs/training/selection.json"), "Reviewed decision changed")
    source = root / "experiments" / choice["source_run"]
    check(digest(source / "manifest.json") == record["tuning_manifest_sha256"],
          "Tuning manifest changed")
    tuned = read_json(source / "manifest.json")
    settings = tuned["fixed_config"]
    check(choice["params"] == read_json(source / "best_params.json")["xgboost"]
          and choice["trial"] == tuned["best_trials"]["xgboost"]
          and all(choice[k] == settings[k] for k in ("seed", "threads")),
          "Frozen settings disagree with tuning run")
    dev = load_development(root / "data/mimiciv_3_1/releases", settings)
    check(dev.provenance == choice["data"] == record["data"] == tuned["data"],
          "Development split, release or folds changed")
    oof_path = source / "xgboost/oof_predictions.csv"
    check(oof_path == root / choice["oof_path"] and digest(oof_path) == choice["oof_sha256"],
          "Development predictions changed")
    oof = read_csv(oof_path)
    validate_oof(oof, dev.rows[["subject_id", TARGET]].assign(fold=dev.folds), ["probability"])
    check(choice["threshold"] == choose_threshold(oof[TARGET], oof.probability),
          "Frozen cutoff differs from the development cutoff")
    return choice, dev


def fit_pipeline(dev, choice, out):
    """Fit on raw development predictors only. Verify persistence before test access."""
    model = build_model("xgboost", choice["params"], choice["seed"], choice["threads"])
    pipeline = Pipeline([("preprocess", TabularPreprocessor(dev.limit)), ("model", model)])
    x = dev.rows[dev.predictors]
    pipeline.fit(x, dev.rows[TARGET])
    check(list(pipeline.classes_) == [0, 1], "Unexpected class order")
    meta = feature_metadata(pipeline["preprocess"], dev.rows)
    meta["fit_partition"] = "development"
    write_json(out / "feature_metadata.json", meta)
    bundle = {"pipeline": pipeline, "features": dev.predictors, "target": TARGET,
              "observation_hours": 24, "outcome_end_hours": 168, "threshold": choice["threshold"],
              "selection": choice, "purpose": "frozen internal evaluation"}
    path = out / "model.joblib"
    joblib.dump(bundle, path, compress=3)
    saved = joblib.load(path)
    probe = x.iloc[:32]
    np.testing.assert_array_equal(saved["pipeline"].predict_proba(probe), pipeline.predict_proba(probe))
    return saved["pipeline"]


def check_test_rows(rows, assignments, dev, n):
    check(list(rows) == [*IDS, *dev.predictors, TARGET], "Unexpected test schema")
    check(len(rows) == n and set(rows[TARGET]) == {0, 1}, "Wrong test size or labels")
    check(rows[IDS].notna().all().all() and rows.subject_id.is_unique and rows.stay_id.is_unique,
          "Expected one complete test stay per patient")
    check(not any(rows[col].isin(dev.rows[col]).any() for col in IDS), "Development/test overlap")
    # The shared assignment file can also contain patients exclusive to the original variant.
    check(assignments.subject_id.is_unique, "Duplicate patient assignment")
    members = assignments.loc[assignments.split.eq("test"), [*IDS, TARGET]]
    check(len(rows[[*IDS, TARGET]].merge(members, how="inner", validate="one_to_one")) == n,
          "Test membership, stay or outcome disagrees with release assignment")


def score_once(root, dev, choice, pipeline, config, out):
    release = root / "data/mimiciv_3_1/releases" / dev.provenance["release"]
    manifest = read_json(release / "manifest.json")
    check(digest(release / "manifest.json") == dev.provenance["release_manifest_sha256"],
          "Release changed before scoring")
    variant = dev.provenance["variant"]
    name = f"{variant}/split/test.csv"
    raw = (release / name).read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    check(checksum == manifest["file_checksums"][name], "Test release checksum mismatch")
    test = read_csv(io.BytesIO(raw))
    assigned = manifest["assignment_file"]
    check(digest(release / assigned) == manifest["file_checksums"][assigned], "Assignments changed")
    check_test_rows(test, read_csv(release / assigned), dev, config["expected_test_patients"])
    p = pipeline.predict_proba(test[dev.predictors])[:, 1].astype(np.float64)
    check(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid test probabilities")
    predictions = test[["subject_id", TARGET]].assign(
        probability=p, predicted_positive=(p >= choice["threshold"]).astype(int))
    predictions.to_csv(out / PREDICTIONS, index=False, mode="x")
    pd.testing.assert_frame_equal(predictions, read_csv(out / PREDICTIONS), check_exact=True)
    return checksum


def run_final_evaluation(root, *, evaluate_once=False):
    """Reserve one run exclusively. Replaying reports cannot launch another evaluation."""
    root = Path(root)
    out = root / "experiments" / STAGE / RUN_ID
    config = read_json(root / CONFIG)
    if evaluate_once:
        if out.exists():
            raise FileExistsError("Final evaluation already reserved. Reuse the saved predictions.")
        choice, dev = verify_selection(root, config)
        out.mkdir(parents=True, exist_ok=False)
        pipeline = fit_pipeline(dev, choice, out)
        test_hash = score_once(root, dev, choice, pipeline, config, out)
        # Checkpoint before plotting or bootstrapping. Interrupted reports can resume safely.
        packages = ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "xgboost", "matplotlib")
        write_json(out / "scoring.json", {
            "stage": STAGE, "run_id": RUN_ID, "created_utc": datetime.now(timezone.utc).isoformat(),
            "config": config, "selection": choice, "data": dev.provenance,
            "test_sha256": test_hash, "test_patients": config["expected_test_patients"],
            "test_overlap": 0, "test_prediction_passes": 1, "fits": 1,
            "scope": "Internal held-out evaluation. The 24-hour urine timing limitation applies.",
            "python": platform.python_version(), "packages": {p: version(p) for p in packages},
            **source_record(), "file_checksums": file_checksums(out),
        })
    if not (out / "scoring.json").is_file():
        raise FileNotFoundError("No verified scoring checkpoint. Automatic test scoring is disabled.")
    record = read_json(out / "scoring.json")
    check(record["config"] == config, "Evaluation plan changed since scoring")
    manifest = out / "manifest.json"
    if not manifest.exists():
        check(all(digest(out / k) == v for k, v in record["file_checksums"].items()),
              "Scoring checkpoint checksum mismatch")
        save_report(read_csv(out / PREDICTIONS), record["selection"]["threshold"],
                    config["bootstrap"], out)
        write_json(manifest, {**record, "file_checksums": file_checksums(out)})
    saved = read_json(manifest)
    actual = file_checksums(out)
    check(saved["config"] == config and all(actual.get(k) == v for k, v in saved["file_checksums"].items()),
          "Final result missing or checksum changed")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-once", action="store_true", help="Reserve run_001 and score once")
    args = parser.parse_args()
    out = run_final_evaluation(Path.cwd(), evaluate_once=args.evaluate_once)
    print((out / "test_metrics.csv").read_text())


if __name__ == "__main__":
    main()
