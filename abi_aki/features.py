"""Static baseline vs static plus first-day dynamics, available at ICU hour 24."""

import numpy as np
import pandas as pd

from .events import CHART_ITEMS, LAB_ITEMS
from .labels import available_urine, covered_volume, landmark_assessment, select_weight, urine_intervals


STATS = ["mean", "min", "max", "last", "std", "slope"]
NUMERIC_CONCEPTS = sorted(set(CHART_ITEMS.values()) | set(LAB_ITEMS.values()) | {"myoglobin", "proteinuria"})


def feature_groups():
    # admission_weight_kg: body weight known at admission (latest within the pre-ICU lookback, else first ICU
    # weight), stored by hour 24 -- the same fixed weight the urine KDIGO rules use at the landmark.
    baseline = ["age", "gender", "race", "admission_weight_kg", "history_ckd", "history_diabetes", "history_hypertension",
                "history_hyperlipidemia", "has_prior_admission"]
    dynamic = ["urine_ml", "urine_covered_hours", "fluid_completed_ml", "vasopressor_use", "ventilation_documented", "mannitol_use", "hypertonic_saline_use"]
    for name in NUMERIC_CONCEPTS:
        dynamic.extend(f"{name}_{stat}" for stat in STATS)
    return {"baseline": baseline, "advanced": baseline + dynamic, "dynamic_only": dynamic}


def available_numeric(events, intime, cutoff):
    return events.loc[(events.charttime >= intime) & (events.charttime <= cutoff)
                      & events.storetime.notna() & (events.storetime <= cutoff)].copy()


def build_features(cohort, events, config):
    columns = feature_groups()["advanced"]
    grouped = {name: {key: part for key, part in events[name].groupby("stay_id")} for name in ["numeric", "urine", "rrt", "medications", "ventilation"]}
    rows = []
    for stay in cohort.itertuples():
        cutoff = stay.intime + pd.Timedelta(hours=config["observation_hours"])
        row = {name: np.nan for name in columns}
        row.update(subject_id=int(stay.subject_id), hadm_id=int(stay.hadm_id), stay_id=int(stay.stay_id),
                   prediction_time=cutoff.isoformat(), observation_hours=config["observation_hours"],
                   outcome_end_hours=config["outcome_end_hours"])
        row["feature_schema_version"] = config["feature_schema_version"]
        eligibility_args = [grouped[name].get(stay.stay_id, events[name].iloc[:0]) for name in ["numeric", "urine", "rrt"]]
        row.update(landmark_assessment(stay, *eligibility_args, config))
        for name in ["age", "gender", "race", "history_ckd", "history_diabetes", "history_hypertension", "history_hyperlipidemia", "has_prior_admission"]:
            row[name] = getattr(stay, name, np.nan)
        stay_numeric = grouped["numeric"].get(stay.stay_id, events["numeric"].iloc[:0])
        weight, weight_source = select_weight(stay_numeric.loc[stay_numeric.feature.eq("weight")], stay.intime,
                                              config["weight_lookback_days"], cutoff, stored_by=cutoff)
        row["admission_weight_kg"] = np.nan if weight is None else weight
        row["admission_weight_source"] = weight_source
        numeric = available_numeric(stay_numeric, stay.intime, cutoff)
        for name, part in numeric.groupby("feature"):
            part = part.sort_values(["charttime", "storetime"])
            values = part.value.to_numpy(float)
            hours = (part.charttime - stay.intime).dt.total_seconds().to_numpy() / 3600
            stats = [values.mean(), values.min(), values.max(), values[-1], values.std(ddof=0),
                     np.polyfit(hours, values, 1)[0] if len(np.unique(hours)) > 1 else np.nan]
            for stat, value in zip(STATS, stats):
                if f"{name}_{stat}" in row:
                    row[f"{name}_{stat}"] = float(value)
        urine = grouped["urine"].get(stay.stay_id, events["urine"].iloc[:0])
        # Aggregate first, then reject an entire timestamp if any component is late.
        # Otherwise a late irrigant subtraction would expose an incorrect net volume.
        urine = available_urine(urine, stay.intime, cutoff)
        intervals = urine_intervals(urine, stay.intime, config["observation_hours"], config["urine_max_gap_hours"], config["urine_first_record_policy"])
        row["urine_ml"] = float(sum(amount for _, _, amount in intervals)) if intervals else np.nan
        row["urine_covered_hours"] = covered_volume(intervals, 0, config["observation_hours"])[1]
        med = grouped["medications"].get(stay.stay_id, events["medications"].iloc[:0])
        med = med.loc[(med.starttime >= stay.intime) & (med.starttime <= cutoff) & med.storetime.notna() & (med.storetime <= cutoff)]
        for name in ["mannitol", "hypertonic_saline", "vasopressor"]:
            mapped = name in events["mapping"]["medications"].values()
            row[name + "_use"] = int(med.feature.eq(name).any()) if mapped else np.nan
        completed = med.loc[(med.endtime <= cutoff) & med.amountuom.fillna("").str.lower().eq("ml")]
        row["fluid_completed_ml"] = float(pd.to_numeric(completed.amount, errors="raise").sum())
        ventilation = grouped["ventilation"].get(stay.stay_id, events["ventilation"].iloc[:0])
        row["ventilation_documented"] = int(((ventilation.starttime <= cutoff) & (ventilation.endtime >= stay.intime)
                                              & ventilation.storetime.notna() & (ventilation.storetime <= cutoff)).any())
        rows.append(row)
    return pd.DataFrame(rows)
