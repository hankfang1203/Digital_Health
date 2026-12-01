"""Integrity gate -> retrospective cohort -> temporal features and labels."""

from pathlib import Path

from .cohort import build_cohort
from .data_audit import inspect_dataset, write_json
from .events import extract_events, read_table
from .features import build_features, feature_groups
from .labels import build_labels
from .readiness import assess_training_data
from .storage import save_inspection_tables


def prepare(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("features.csv")):
        raise FileExistsError("Use a new output directory; existing features must not be mixed with a new run")
    audit = inspect_dataset(config["data_root"])
    write_json(output / "data_status.json", audit)
    write_json(output / "config.json", config)
    if not audit["ready"]:
        write_json(output / "status.json", {"status": "skipped_incomplete_dataset", "dependent_steps": ["prepare", "train", "infer", "analyze"]})
        return False
    root = config["data_root"]
    patients = read_table(root, "hosp/patients.csv.gz")
    admissions = read_table(root, "hosp/admissions.csv.gz")
    stays = read_table(root, "icu/icustays.csv.gz")
    cohort, flow = build_cohort(patients, admissions, stays, read_table(root, "hosp/diagnoses_icd.csv.gz"), config)
    write_json(output / "cohort_flow.json", flow)
    if cohort.empty:
        write_json(output / "status.json", {"status": "skipped_no_eligible_cohort"})
        return False
    events = extract_events(root, cohort, config)
    save_inspection_tables(output, cohort, patients, admissions, stays, events)
    features = build_features(cohort, events, config)
    labels = build_labels(cohort, events, config)
    cohort.to_csv(output / "cohort.csv", index=False)
    features.to_csv(output / "features.csv", index=False)
    eligibility_columns = ["subject_id", "hadm_id", "stay_id", "prediction_time", "eligibility_status", "eligibility_reason_codes"]
    eligibility_columns += [name for name in features if name.startswith("at_prediction_")]
    features[eligibility_columns].to_csv(output / "eligibility.csv", index=False)
    labels.to_csv(output / "labels.csv", index=False)
    write_json(output / "item_mapping.json", events["mapping"])
    write_json(output / "feature_groups.json", feature_groups())
    missingness = features[feature_groups()["advanced"]].isna().mean().sort_values(ascending=False)
    missingness.rename("missing_fraction").to_csv(output / "availability.csv")
    _, readiness = assess_training_data(features, labels, config["training_baseline"])
    flow["label_status_counts"] = {str(k): int(v) for k, v in labels.label_status.value_counts().items()}
    flow["supervised_patients"] = readiness["supervised_patients"]
    flow["supervised_class_counts"] = readiness["supervised_class_counts"]
    write_json(output / "cohort_flow.json", flow)
    write_json(output / "flowchart.json", flowchart(flow, features, labels))
    write_json(output / "training_readiness.json", readiness)
    write_json(output / "status.json", {"status": "prepared", "training_ready": readiness["training_ready"], "real_training_completed": False})
    if not readiness["training_ready"]:
        print(f"WARNING: Data extracted but not trainable: {readiness['supervised_class_counts']}; see {output / 'training_readiness.json'}", flush=True)
    return True


def _reason_counts(frame, column):
    codes = frame[column].fillna("").str.split(";").explode()
    return {str(k): int(v) for k, v in codes[codes.ne("")].value_counts().items()}


def flowchart(flow, features, labels):
    """Sequential patient flow: each exclusion box removes patients still in the flow."""
    status = labels.label_status
    steps = [
        ("Adult (>18 y) first ICU stay with acute ABI code", flow["adult_first_icu_with_abi_code"]),
    ]
    exclusions = [
        ("ESRD diagnosis in index admission", flow["adult_first_icu_with_abi_code"] - flow["after_esrd_dialysis_dependence_exclusion"], None),
        ("Dialysis dependence/ESRD in a prior admission", flow["after_esrd_dialysis_dependence_exclusion"] - flow["after_prior_dialysis_dependence_exclusion"], None),
        ("Left ICU or died within 24 h", int(status.eq("censored_before_prediction").sum()), None),
        ("AKI already present by hour 24 (creatinine/urine/RRT)", int(status.eq("excluded_preexisting_aki").sum()), None),
        ("Cannot confirm 'no AKI' by hour 24 (insufficient creatinine/urine/weight)", int(status.eq("unknown_baseline").sum()),
         _reason_counts(labels.loc[status.eq("unknown_baseline")], "label_reason_codes")),
        ("Urine AKI window spans the hour-24 landmark", int(status.eq("excluded_evolving_at_landmark").sum()), None),
        ("Died before day 7 without observed AKI", int(status.eq("censored_before_horizon").sum()),
         _reason_counts(labels.loc[status.eq("censored_before_horizon")], "label_reason_codes")),
        ("Insufficient follow-up data to call non-AKI", int(status.eq("unknown_outcome").sum()),
         _reason_counts(labels.loc[status.eq("unknown_outcome")], "label_reason_codes")),
    ]
    positive, negative = int(status.eq("positive").sum()), int(status.eq("negative").sum())
    included = labels.loc[status.isin(["positive", "negative"])].merge(features[["stay_id", "eligibility_status"]], on="stay_id")
    return {
        "start": {"label": steps[0][0], "n": int(steps[0][1])},
        "exclusions": [{"label": label, "n": int(n), **({"reasons": reasons} if reasons else {})} for label, n, reasons in exclusions],
        "included": positive + negative,
        "aki_group": positive,
        "non_aki_group": negative,
        "aki_first_source": {str(k): int(v) for k, v in labels.loc[status.eq("positive"), "first_aki_source"].value_counts().items()},
        "included_baseline_confirmed": {str(k): int(v) for k, v in labels.loc[status.isin(["positive", "negative"]), "baseline_confirmed"].value_counts().items()} if "baseline_confirmed" in labels else {},
        "non_aki_followup_end": {str(k): int(v) for k, v in labels.loc[status.eq("negative"), "followup_end"].value_counts().items()},
        "included_confirmed_at_hour24": {str(k): int(v) for k, v in included.eligibility_status.value_counts().items()},
        "upstream": {k: flow[k] for k in ["all_icu_stays", "first_icu_patients", "adults"]},
        "consistency_check": int(steps[0][1]) - sum(int(n) for _, n, _ in exclusions) == positive + negative,
    }
