"""Document the Baseline / Advanced feature sets, their sources and which survived training filtering.

Example:
  .venv/bin/python scripts/make_feature_list.py --prepared artifacts/sensitivity_20261125/primary \
      --run artifacts/runs_20261125/primary --output outcome/FEATURES.md
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from abi_aki.storage import prepared_metadata_path

from abi_aki.events import CHART_ITEMS, LAB_ITEMS, LIMITS
from abi_aki.features import NUMERIC_CONCEPTS, STATS, feature_groups

BASELINE_DESCRIPTION = {
    "age": ("Age at index ICU admission (years)", "patients.anchor_age + ICU year − anchor_year"),
    "gender": ("Sex (categorical, one-hot)", "patients.gender"),
    "race": ("Race as recorded at the index admission (categorical, one-hot over raw categories)", "admissions.race"),
    "admission_weight_kg": ("Body weight at admission (kg): latest within 14 days before ICU, else first ICU weight; must be stored by hour 24",
                            "chartevents 226512/224639 (incl. pre-ICU) + OMR 'Weight (Lbs)'"),
    "history_ckd": ("Chronic kidney disease in a PRIOR admission (1/0)", "diagnoses_icd ICD-9 585* / ICD-10 N18*"),
    "history_diabetes": ("Diabetes in a PRIOR admission (1/0)", "ICD-9 250* / ICD-10 E10, E11, E13"),
    "history_hypertension": ("Hypertension in a PRIOR admission (1/0)", "ICD-9 401–405 / ICD-10 I10–I13, I15"),
    "history_hyperlipidemia": ("Hyperlipidemia in a PRIOR admission (1/0)", "ICD-9 272* / ICD-10 E78*"),
    "has_prior_admission": ("Any hospital admission discharged before this admission (1/0); tells the model whether 0 history means 'no record'", "admissions"),
}
OTHER_DYNAMIC = {
    "urine_ml": ("Total urine output in recorded intervals within 0–24 h (mL; GU irrigant subtracted)", "outputevents (MIT-LCP urine items)"),
    "urine_covered_hours": ("Hours of 0–24 h covered by valid urine intervals (≤6 h each, first record anchors)", "outputevents"),
    "fluid_completed_ml": ("Volume (mL) of inputs started ≥ICU admission and ENDED by hour 24 (not total ongoing infusion volume)", "inputevents"),
    "vasopressor_use": ("Any norepinephrine/epinephrine/phenylephrine/vasopressin/dopamine started 0–24 h (1/0)", "inputevents (d_items label match)"),
    "ventilation_documented": ("Invasive ventilation procedure overlapping 0–24 h (1/0)", "procedureevents itemid 225792"),
    "mannitol_use": ("Mannitol started 0–24 h (1/0)", "inputevents (d_items label match)"),
    "hypertonic_saline_use": ("3% / 7.5% / 23.4% saline started 0–24 h (1/0)", "inputevents (d_items label match)"),
}
STAT_TEXT = {"mean": "mean", "min": "minimum", "max": "maximum", "last": "last value", "std": "population SD", "slope": "linear slope per hour"}


def items_for(concept, mapping):
    chart = sorted(int(k) for k, v in CHART_ITEMS.items() if v == concept)
    lab = sorted(int(k) for k, v in mapping.get("lab", {}).items() if v == concept)
    parts = []
    if chart:
        parts.append("chartevents " + ", ".join(map(str, chart)))
    if lab:
        parts.append("labevents " + ", ".join(map(str, lab)))
    return "; ".join(parts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    groups = feature_groups()
    mapping = json.loads(prepared_metadata_path(args.prepared, "item_mapping.json").read_text())
    experiment = json.loads((args.run / "experiment.json").read_text())
    retained = {e["experiment"]: set(e["retained_features"]) for e in experiment["experiments"]}
    kept = retained.get("advanced__lr") or next(iter(v for k, v in retained.items() if k.startswith("advanced")))
    labels = pd.read_csv(args.prepared / "labels.csv")
    features = pd.read_csv(args.prepared / "features.csv")
    analysed = features.loc[features.stay_id.isin(labels.loc[labels.label_status.isin(["positive", "negative"]), "stay_id"])]
    missing = analysed[groups["advanced"]].isna().mean()

    lines = ["# Feature sets used by the ABI→AKI models", "",
             f"Source: `{args.prepared}` (features) and `{args.run}` (training). Missing % is in the analysed cohort (n={len(analysed)}).", "",
             "## Summary", "",
             "| Set | Candidate features | Retained after training-fold filtering (>20% missing dropped) |", "|---|---:|---:|",
             f"| Baseline | {len(groups['baseline'])} | {len(retained.get('baseline__lr', groups['baseline']))} |",
             f"| Advanced = Baseline + first-day dynamics | {len(groups['advanced'])} ({len(groups['baseline'])} + {len(groups['dynamic_only'])}) | {len(kept)} |", "",
             "Every Advanced dynamic value must be charted in ICU hours 0–24 **and** stored (`storetime`) by hour 24. "
             "Numeric features are clipped at the training 1st/99th percentiles, median-imputed with a missing-indicator column, and standardized; "
             "`gender` and `race` are one-hot encoded. All of this is fitted inside each training fold.", "",
             "## 1. Baseline (static, known at admission)", "",
             "| Feature | Meaning | Source |", "|---|---|---|"]
    for name in groups["baseline"]:
        meaning, source = BASELINE_DESCRIPTION[name]
        lines.append(f"| `{name}` | {meaning} | {source} |")
    lines += ["", "Not in Baseline on purpose: ABI subtype flags and current-admission diagnoses (discharge ICD codes are not known at hour 24), "
              "admission height (ICU height is Advanced but ~99% missing).", "",
              "## 2. Advanced = Baseline + the following first-day (0–24 h) dynamic features", "",
              f"### 2a. Numeric time series: {len(NUMERIC_CONCEPTS)} concepts × {len(STATS)} statistics = {len(NUMERIC_CONCEPTS) * len(STATS)} features", "",
              "Statistics per concept: " + ", ".join(f"`{s}` ({STAT_TEXT[s]})" for s in STATS) + ". `std` needs ≥1 value, `slope` ≥2 distinct times.", "",
              "| Concept | Source item IDs | Valid range kept | Missing % (mean) | Statistics retained in training |", "|---|---|---|---:|---|"]
    for concept in NUMERIC_CONCEPTS:
        cols = [f"{concept}_{s}" for s in STATS]
        kept_stats = [s for s in STATS if f"{concept}_{s}" in kept]
        bounds = LIMITS.get(concept)
        lines.append(f"| `{concept}` | {items_for(concept, mapping) or '—'} | {f'{bounds[0]}–{bounds[1]}' if bounds else '—'} | "
                     f"{100 * missing[f'{concept}_mean']:.1f} | {', '.join(kept_stats) if kept_stats else '**none (all dropped)**'} |")
    lines += ["", "### 2b. Urine, fluids and treatments (7 features)", "",
              "| Feature | Meaning | Source | Missing % | Retained |", "|---|---|---|---:|---|"]
    for name in groups["dynamic_only"]:
        if name in OTHER_DYNAMIC:
            meaning, source = OTHER_DYNAMIC[name]
            lines.append(f"| `{name}` | {meaning} | {source} | {100 * missing[name]:.1f} | {'yes' if name in kept else 'no'} |")
    med = {}
    for itemid, name in mapping.get("medications", {}).items():
        med.setdefault(name, []).append(itemid)
    lines += ["", "Medication item IDs matched from `d_items`: " + "; ".join(f"{k}: {', '.join(sorted(v))}" for k, v in med.items()) + ".", "",
              "## 3. Advanced features dropped by the >20% training-missingness rule", "",
              ", ".join(f"`{c}` ({100 * missing[c]:.0f}%)" for c in groups["advanced"] if c not in kept) or "None", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
