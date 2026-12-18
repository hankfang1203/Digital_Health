"""Summarize supervised-cohort feasibility without changing clinical labels."""

import json
from pathlib import Path

import pandas as pd

from .storage import prepared_metadata_path

LABEL_STATUSES = {"positive", "negative", "unknown_baseline", "unknown_outcome", "censored_before_prediction",
                  "censored_before_horizon", "excluded_preexisting_aki", "excluded_evolving_at_landmark"}
ELIGIBILITY_STATUSES = {"eligible", "unknown_baseline", "preexisting_aki", "not_in_icu_at_prediction"}
# Patients a model may score at hour 24 under each training-baseline policy.
SCORABLE = {"retrospective": {"eligible", "unknown_baseline"}, "landmark": {"eligible"},
            "all_in_icu": {"eligible", "unknown_baseline", "preexisting_aki"}}


class TrainingDataError(ValueError):
    """Extraction completed, but the observed cohort cannot support training."""


def assess_training_data(features, labels, training_baseline="retrospective"):
    """Return the original supervised subset and an aggregate readiness report.

    Readiness is a minimum class-count gate, not a guarantee that every configured
    split, cross-validation fold, or model can be fitted.
    """
    for name, frame, required in [
        ("features", features, {"subject_id", "stay_id", "eligibility_status"}),
        ("labels", labels, {"stay_id", "aki_label", "label_status"}),
    ]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} missing columns: {sorted(missing)}")
        if frame.stay_id.isna().any() or not frame.stay_id.is_unique:
            raise ValueError(f"{name} requires nonmissing, unique stay IDs")
    if features.subject_id.isna().any() or not features.subject_id.is_unique:
        raise ValueError("Expected one index ICU row per patient with nonmissing subject IDs")
    if set(features.stay_id) != set(labels.stay_id):
        raise ValueError("Feature/label stay IDs do not match; do not silently drop unmatched patients")
    if features.eligibility_status.isna().any() or labels.label_status.isna().any():
        raise ValueError("Eligibility and label statuses must be nonmissing")
    if not set(features.eligibility_status).issubset(ELIGIBILITY_STATUSES):
        raise ValueError("Unrecognized eligibility status")
    if not set(labels.label_status).issubset(LABEL_STATUSES):
        raise ValueError("Unrecognized label status")
    expected = labels.label_status.map({"positive": 1, "negative": 0})
    observed = expected.notna()
    if (not labels.loc[observed, "aki_label"].eq(expected[observed]).all()
            or labels.loc[~observed, "aki_label"].notna().any()):
        raise ValueError("Label values must agree with positive=1, negative=0; other states must remain unlabeled")
    frame = features.merge(labels[["stay_id", "aki_label", "label_status"]], on="stay_id", validate="one_to_one")
    # Cohort membership is decided retrospectively (labels) by default; model INPUTS remain
    # restricted to data stored by hour 24 regardless of this policy.
    usable = frame.loc[frame.eligibility_status.isin(SCORABLE[training_baseline])
                       & frame.label_status.isin(["positive", "negative"])].copy().reset_index(drop=True)
    usable["aki_label"] = usable.aki_label.astype(int)
    counts = {str(value): int(usable.aki_label.eq(value).sum()) for value in [0, 1]}
    reasons = []
    if usable.empty:
        reasons.append("No patients have an observed outcome under the configured training-baseline policy")
    if not all(counts.values()):
        reasons.append("Both AKI=1 and non-AKI=0 are required")
    elif min(counts.values()) < 10:
        reasons.append("At least ten patients per class are required for train/validation/test splitting")
    def value_counts(series):
        return {str(k): int(v) for k, v in series.value_counts().items()}
    report = {
        "training_ready": not reasons,
        "training_baseline": training_baseline,
        "readiness_scope": "Minimum cohort/class counts; configured splits and CV are checked during training",
        "feature_patients": len(features),
        "eligibility_counts": value_counts(features.eligibility_status),
        "label_status_counts": value_counts(labels.label_status),
        "eligible_at_prediction": int(features.eligibility_status.eq("eligible").sum()),
        "observed_label_counts_before_eligibility": {str(v): int(labels.aki_label.eq(v).sum()) for v in [0, 1]},
        "supervised_patients": len(usable),
        "supervised_class_counts": counts,
        "reasons": reasons,
        "note": "Prepared files do not guarantee a trainable cohort. Unknown/censored patients remain unlabeled. Review observation coverage before changing the protocol.",
    }
    for column in ["baseline_creatinine_assessable", "baseline_urine_assessable"]:
        if column in labels:
            report[column + "_patients"] = int(labels[column].eq(True).sum())
    return usable, report


def read_training_data(prepared):
    prepared = Path(prepared)
    config_path = prepared_metadata_path(prepared, "config.json")
    policy = json.loads(config_path.read_text()).get("training_baseline", "landmark") if config_path.exists() else "retrospective"
    return assess_training_data(pd.read_csv(prepared / "features.csv"), pd.read_csv(prepared / "labels.csv"), policy)


def require_trainable(report):
    if report["training_ready"]:
        return
    counts = report["supervised_class_counts"]
    raise TrainingDataError(
        f"Training unavailable: {report['feature_patients']} prepared patients; "
        f"{report['eligible_at_prediction']} confirmed eligible at hour 24; "
        f"{report['supervised_patients']} with observed outcomes (training baseline: {report['training_baseline']}) "
        f"(AKI=1: {counts['1']}, non-AKI=0: {counts['0']}). "
        + "; ".join(report["reasons"])
        + ". Run train_inference.py --data-dir <prepared-directory> --check-data "
        "for the eligibility/label breakdown. Do not relabel unknown/censored patients as negative."
    )
