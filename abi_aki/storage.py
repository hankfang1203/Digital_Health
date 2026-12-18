"""Inspection tables retain patient -> admission -> ICU relations and event times.

Only features.csv and labels.csv feed model training. Historical/future encounter
metadata and outcome-period events are deliberately stored separately.
"""

from pathlib import Path

from .data_audit import write_json


def prepared_metadata_path(prepared, name):
    """Prefer structured export metadata while supporting older flat outputs."""
    prepared = Path(prepared)
    nested = prepared / "metadata" / name
    return nested if nested.is_file() else prepared / name


def save_inspection_tables(output, cohort, patients, admissions, stays, events):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    subjects = set(cohort.subject_id)
    layouts = [
        ("patients.csv", patients, ["subject_id", "gender", "anchor_age", "anchor_year"]),
        ("admissions.csv", admissions, ["subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "race", "admission_type"]),
        ("icu_stays.csv", stays, ["subject_id", "hadm_id", "stay_id", "intime", "outtime", "first_careunit", "last_careunit"]),
    ]
    counts = {}
    for name, table, columns in layouts:
        selected = table.loc[table.subject_id.isin(subjects), [c for c in columns if c in table]].copy()
        if name == "icu_stays.csv":
            selected["is_selected_index_stay"] = selected.stay_id.isin(cohort.stay_id)
        selected.to_csv(output / name, index=False)
        counts[name] = len(selected)
    event_dir = output / "events"
    event_dir.mkdir(exist_ok=True)
    for name in ["numeric", "urine", "rrt", "medications", "ventilation"]:
        events[name].to_csv(event_dir / f"{name}.csv.gz", index=False, compression="gzip")
        counts[f"events/{name}.csv.gz"] = len(events[name])
    write_json(output / "data_structure.json", {
        "format": "Normalized CSV tables plus a flat modeling table",
        "relationships": ["patients.subject_id -> admissions.subject_id", "admissions.hadm_id -> icu_stays.hadm_id", "icu_stays.stay_id -> features.stay_id / labels.stay_id / events.stay_id"],
        "row_counts": counts,
        "model_input": "features.csv: one row per selected first ICU stay; explicit static/advanced allowlists only",
        "model_target": "labels.csv: eligibility/outcomes kept separate from predictors",
        "encounter_scope": "All recorded admissions and ICU stays for candidate subjects; later encounters are inspection metadata, NEVER predictors",
        "event_scope": "Selected index ICU through day 7; numeric labs may include prior seven days. Filter charttime AND storetime for landmark inputs",
        "numeric_hadm_id": "hadm_id/stay_id identify the assigned index-stay context; source_hadm_id preserves original lab/chart admission when available",
        "demographics": "Gender/age anchor at patient level, race at admission level, age at index stay. Height and weight are timestamped measurements, not assumed known before admission",
        "excluded_patients": "Candidate rows remain in cohort/features/labels with reasons; training selects eligible observed outcomes without deleting source data",
    })
