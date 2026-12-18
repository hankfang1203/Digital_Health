"""Table 1 (AKI vs non-AKI) for the analysed cohort of a prepared/relabelled directory.

Population: patients with label positive or negative (the analysed cohort in the flowchart).
Only hour-24 information is shown as baseline characteristics; outcome rows are descriptive.

Example:
  .venv/bin/python scripts/make_table1.py --prepared artifacts/sensitivity_20261125/primary --output outcome
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from abi_aki.storage import prepared_metadata_path

RACE_GROUPS = [("White", "WHITE"), ("Black", "BLACK"), ("Hispanic/Latino", "HISPANIC"), ("Asian", "ASIAN")]
UNKNOWN_RACE = {"UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER"}


def race_group(value):
    value = str(value).upper()
    if value in UNKNOWN_RACE or value == "NAN":
        return "Unknown/declined"
    for label, prefix in RACE_GROUPS:
        if value.startswith(prefix) or (prefix == "HISPANIC" and "LATINO" in value):
            return label
    return "Other"


def unit_group(value):
    value = str(value)
    if "Neuro" in value:
        return "Neuro ICU / stepdown / intermediate"
    if "Trauma" in value or value.startswith("Surgical"):
        return "Surgical / trauma ICU"
    if value.startswith("Medical Intensive"):
        return "Medical ICU"
    if "Cardiac" in value or "Coronary" in value:
        return "Cardiac ICU (CVICU / CCU)"
    return "Mixed medical/surgical ICU"


# (section, label, column, kind) ; kind: cont | bin | cat
ROWS = [
    ("Demographics", "Age, years", "age", "cont"),
    ("Demographics", "Gender", "gender_label", "cat"),
    ("Demographics", "Race", "race_group", "cat"),
    ("Demographics", "First ICU unit", "unit_group", "cat"),
    ("ABI subtype (overlapping)", "Traumatic brain injury", "abi_tbi", "bin"),
    ("ABI subtype (overlapping)", "Epidural hemorrhage", "abi_epidural", "bin"),
    ("ABI subtype (overlapping)", "Subdural hemorrhage", "abi_subdural", "bin"),
    ("ABI subtype (overlapping)", "Subarachnoid hemorrhage", "abi_subarachnoid", "bin"),
    ("ABI subtype (overlapping)", "Intracerebral hemorrhage", "abi_intracerebral", "bin"),
    ("ABI subtype (overlapping)", "Ischemic stroke", "abi_ischemic_stroke", "bin"),
    ("Prior-admission history", "Chronic kidney disease", "history_ckd", "bin"),
    ("Prior-admission history", "Diabetes", "history_diabetes", "bin"),
    ("Prior-admission history", "Hypertension", "history_hypertension", "bin"),
    ("Prior-admission history", "Hyperlipidemia", "history_hyperlipidemia", "bin"),
    ("Prior-admission history", "Any prior hospital admission", "has_prior_admission", "bin"),
    ("Body size", "Weight, kg (fixed weight for urine KDIGO)", "weight_kg", "cont"),
    ("Neurological status, 0-24 h", "GCS eye, minimum", "gcs_eye_min", "cont"),
    ("Neurological status, 0-24 h", "GCS verbal, minimum", "gcs_verbal_min", "cont"),
    ("Neurological status, 0-24 h", "GCS motor, minimum", "gcs_motor_min", "cont"),
    ("Neurological status, 0-24 h", "ICP monitored (any ICP value)", "icp_measured", "bin"),
    ("Vital signs, 0-24 h", "Heart rate, mean (bpm)", "heart_rate_mean", "cont"),
    ("Vital signs, 0-24 h", "Mean arterial pressure, minimum (mmHg)", "map_min", "cont"),
    ("Vital signs, 0-24 h", "Systolic BP, minimum (mmHg)", "sbp_min", "cont"),
    ("Vital signs, 0-24 h", "Respiratory rate, mean (/min)", "resp_rate_mean", "cont"),
    ("Vital signs, 0-24 h", "SpO2, minimum (%)", "spo2_min", "cont"),
    ("Vital signs, 0-24 h", "Temperature, maximum (C)", "temperature_max", "cont"),
    ("Laboratory, 0-24 h", "Creatinine, last (mg/dL)", "creatinine_last", "cont"),
    ("Laboratory, 0-24 h", "Creatinine, maximum (mg/dL)", "creatinine_max", "cont"),
    ("Laboratory, 0-24 h", "BUN, last (mg/dL)", "bun_last", "cont"),
    ("Laboratory, 0-24 h", "Sodium, maximum (mEq/L)", "sodium_max", "cont"),
    ("Laboratory, 0-24 h", "Potassium, last (mEq/L)", "potassium_last", "cont"),
    ("Laboratory, 0-24 h", "Bicarbonate, minimum (mEq/L)", "bicarbonate_min", "cont"),
    ("Laboratory, 0-24 h", "Glucose, maximum (mg/dL)", "glucose_max", "cont"),
    ("Laboratory, 0-24 h", "Lactate, maximum (mmol/L)", "lactate_max", "cont"),
    ("Laboratory, 0-24 h", "Hemoglobin, minimum (g/dL)", "hemoglobin_min", "cont"),
    ("Laboratory, 0-24 h", "Platelets, minimum (K/uL)", "platelets_min", "cont"),
    ("Laboratory, 0-24 h", "WBC, maximum (K/uL)", "wbc_max", "cont"),
    ("Fluids and urine, 0-24 h", "Urine output recorded, mL", "urine_ml", "cont"),
    ("Fluids and urine, 0-24 h", "Hours covered by urine records", "urine_covered_hours", "cont"),
    ("Fluids and urine, 0-24 h", "Urine rate over covered hours, mL/kg/h", "urine_rate", "cont"),
    ("Fluids and urine, 0-24 h", "Completed fluid input, mL", "fluid_completed_ml", "cont"),
    ("Treatments, 0-24 h", "Vasopressor", "vasopressor_use", "bin"),
    ("Treatments, 0-24 h", "Invasive ventilation documented", "ventilation_documented", "bin"),
    ("Treatments, 0-24 h", "Mannitol", "mannitol_use", "bin"),
    ("Treatments, 0-24 h", "Hypertonic saline", "hypertonic_saline_use", "bin"),
    ("Baseline kidney ascertainment", "Pre-ICU creatinine reference available", "pre_icu_reference", "bin"),
    ("Baseline kidney ascertainment", "Absence of AKI at hour 24 demonstrable", "baseline_confirmed", "bin"),
    ("Outcomes (descriptive)", "Maximum KDIGO stage in follow-up", "max_aki_stage", "cat"),
    ("Outcomes (descriptive)", "First AKI criterion", "first_aki_source", "cat"),
    ("Outcomes (descriptive)", "Hours from ICU admission to first AKI", "first_aki_hour", "cont"),
    ("Outcomes (descriptive)", "Follow-up end", "followup_end", "cat"),
    ("Outcomes (descriptive)", "ICU length of stay, days", "los", "cont"),
    ("Outcomes (descriptive)", "In-hospital death", "hospital_expire_flag", "bin"),
]
OUTCOME_SECTION = "Outcomes (descriptive)"


def load(prepared):
    prepared = Path(prepared)
    cohort = pd.read_csv(prepared / "cohort.csv", low_memory=False)
    features = pd.read_csv(prepared / "features.csv", low_memory=False)
    labels = pd.read_csv(prepared / "labels.csv", low_memory=False)
    labels = labels.loc[labels.label_status.isin(["positive", "negative"])]
    frame = labels.merge(features, on="stay_id", validate="one_to_one", suffixes=("", "_feature"))
    frame = frame.merge(cohort, on="stay_id", validate="one_to_one", suffixes=("", "_cohort"))
    frame["gender_label"] = frame.gender.map({"M": "Male", "F": "Female"})
    frame["race_group"] = frame.race.map(race_group)
    frame["unit_group"] = frame.first_careunit.map(unit_group)
    frame["icp_measured"] = frame.icp_mean.notna().astype(int)
    frame["urine_rate"] = frame.urine_ml / frame.urine_covered_hours.replace(0, np.nan) / frame.weight_kg
    frame["pre_icu_reference"] = frame.baseline_creatinine_reference_source.eq("pre_icu").astype(int) \
        if "baseline_creatinine_reference_source" in frame else np.nan
    frame["baseline_confirmed"] = frame.baseline_confirmed.astype(str).str.lower().eq("true").astype(int)
    frame["group"] = np.where(frame.aki_label.eq(1), "AKI", "Non-AKI")
    return frame


def smd_continuous(a, b):
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else np.nan


def fmt_p(p):
    if p is None or pd.isna(p):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def count_pct(mask):
    return f"{int(mask.sum())} ({100 * mask.mean():.1f}%)" if len(mask) else "—"


def build(frame, section_filter):
    """One row per continuous variable (mean ± SD) or per category level (n (%)), as in a standard Table 1."""
    non, aki = frame.loc[frame.group.eq("Non-AKI")], frame.loc[frame.group.eq("AKI")]
    n_total = len(frame)
    rows = [{"section": "", "Feature": "Number of patients", "Category": "-", "Missing Data, n (%)": "-",
             "Non-AKI": str(len(non)), "AKI": str(len(aki)), "p-value": "", "SMD": ""}]
    for section, label, column, kind in ROWS:
        if column not in frame or not section_filter(section):
            continue
        descriptive = section == OUTCOME_SECTION
        missing = int(frame[column].isna().sum())
        missing_text = f"{missing} ({100 * missing / n_total:.1f}%)"
        if column.startswith("first_aki"):
            missing_text = "n/a (non-AKI)"
        if kind == "cont":
            a, b = non[column].dropna(), aki[column].dropna()
            fmt = lambda v: f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else "—"
            p = None if descriptive or len(a) < 2 or len(b) < 2 else stats.ttest_ind(b, a, equal_var=False).pvalue
            smd = "" if descriptive or len(a) < 2 or len(b) < 2 else f"{smd_continuous(b, a):.2f}"
            rows.append({"section": section, "Feature": label, "Category": "-", "Missing Data, n (%)": missing_text,
                         "Non-AKI": fmt(a), "AKI": fmt(b), "p-value": fmt_p(p), "SMD": smd})
            continue
        if kind == "bin":
            values = frame[column].map({0: "No (0)", 1: "Yes (1)", 0.0: "No (0)", 1.0: "Yes (1)"})
            levels = ["No (0)", "Yes (1)"]
        else:
            values = frame[column].astype("object")
            levels = list(values.dropna().value_counts().index)
        observed = values.notna()
        p = None
        if not descriptive and len(levels) > 1:
            table = pd.crosstab(frame.loc[observed, "group"], values[observed])
            if table.shape[0] == 2 and table.shape[1] > 1:
                p = stats.chi2_contingency(table)[1]
        for i, level in enumerate(levels):
            # Percentages use patients with a recorded value in that group as denominator.
            rows.append({"section": section, "Feature": label if i == 0 else "", "Category": level,
                         "Missing Data, n (%)": missing_text if i == 0 else "",
                         "Non-AKI": count_pct(values.loc[non.index].dropna().eq(level)),
                         "AKI": count_pct(values.loc[aki.index].dropna().eq(level)),
                         "p-value": fmt_p(p) if i == 0 else "", "SMD": ""})
    return pd.DataFrame(rows)


NOTES = ("Continuous variables: mean ± SD (Welch t-test); categorical: n (%) with the patients who have a recorded value as denominator "
         "(chi-square test). Missing Data counts the whole analysed cohort before imputation. SMD = standardized mean difference "
         "(AKI − non-AKI). First-day variables were charted in ICU hours 0–24 and stored by hour 24. Treatment and history flags are 0 "
         "when no record exists. Race is grouped for display only.")
DISPLAY = ["Feature", "Category", "Missing Data, n (%)", "Non-AKI", "AKI", "p-value"]


def headers(frame):
    return {"Non-AKI": f"Non-AKI (n={int(frame.group.eq('Non-AKI').sum())})", "AKI": f"AKI (n={int(frame.group.eq('AKI').sum())})"}


def to_markdown(table, title, meta, frame):
    shown = table.rename(columns=headers(frame))
    columns = [headers(frame).get(c, c) for c in DISPLAY]
    lines = [f"# {title}", "", meta, "", NOTES, "", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    current = None
    for record in shown.to_dict("records"):
        if record["section"] and record["section"] != current:
            current = record["section"]
            lines.append(f"| **{current}** |" + " |" * (len(columns) - 1))
        lines.append("| " + " | ".join(str(record[c]) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def to_docx(table, title, meta, frame, path):
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Pt, RGBColor
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    def shade(cell, color):
        properties = cell._tc.get_or_add_tcPr()
        fill = OxmlElement("w:shd"); fill.set(qn("w:val"), "clear"); fill.set(qn("w:fill"), color)
        properties.append(fill)

    document = Document()
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    document.add_heading(title, level=1)
    document.add_paragraph(meta).runs[0].font.size = Pt(8)
    shown = table.rename(columns=headers(frame))
    columns = [headers(frame).get(c, c) for c in DISPLAY]
    grid = document.add_table(rows=1, cols=len(columns))
    grid.style = "Table Grid"
    for cell, name in zip(grid.rows[0].cells, columns):
        cell.text = name
        cell.paragraphs[0].runs[0].bold = True
        shade(cell, "E8EDF5")
    current = None
    for record in shown.to_dict("records"):
        if record["section"] and record["section"] != current:
            current = record["section"]
            cells = grid.add_row().cells
            merged = cells[0].merge(cells[-1])
            merged.text = current
            merged.paragraphs[0].runs[0].bold = True
            shade(merged, "F4F6FA")
        cells = grid.add_row().cells
        for cell, column in zip(cells, columns):
            cell.text = str(record[column])
    for row in grid.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(8)
    note = document.add_paragraph(NOTES)
    note.runs[0].font.size = Pt(7)
    note.runs[0].font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    document.save(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    frame = load(args.prepared)
    config = json.loads(prepared_metadata_path(args.prepared, "config.json").read_text())
    meta = (f"Source: {args.prepared}. MIMIC-IV {config['dataset_version']}, schema v{config['feature_schema_version']}; "
            f"outcome: new KDIGO AKI in (24 h, min(ICU discharge, 168 h)]; criteria={config.get('aki_criteria', 'creatinine_and_urine')}, "
            f"baseline_requirement={config.get('baseline_requirement')}.")
    for stem, title, keep in [
        ("table1", "Table 1. Patient characteristics before imputation, by incident AKI", lambda s: s != OUTCOME_SECTION),
        ("table1_outcomes", "Supplementary Table. Outcomes by incident AKI (descriptive)", lambda s: s == OUTCOME_SECTION),
    ]:
        table = build(frame, keep)
        table.rename(columns=headers(frame)).to_csv(args.output / f"{stem}.csv", index=False)
        (args.output / f"{stem}.md").write_text(to_markdown(table, title, meta, frame))
        to_docx(table, title, meta, frame, args.output / f"{stem}.docx")
    print(f"Table 1: {len(frame)} patients -> {args.output.resolve()}")


if __name__ == "__main__":
    main()
