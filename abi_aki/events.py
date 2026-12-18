"""Chunked MIMIC CSV extraction and explicit unit/time normalization."""

from pathlib import Path

import numpy as np
import pandas as pd


# Numeric concepts; retain separate GCS components (no invented total for intubation).
CHART_ITEMS = {
    220045: "heart_rate", 220050: "sbp", 220179: "sbp", 225309: "sbp",
    220051: "dbp", 220180: "dbp", 225310: "dbp",
    220052: "map", 220181: "map", 225312: "map",
    220210: "resp_rate", 224690: "resp_rate", 220277: "spo2",
    223761: "temperature", 223762: "temperature",
    226512: "weight", 224639: "weight",
    226707: "height", 226730: "height",
    220739: "gcs_eye", 223900: "gcs_verbal", 223901: "gcs_motor", 220765: "icp",
}
LAB_ITEMS = {
    50912: "creatinine", 51006: "bun", 50983: "sodium", 50971: "potassium",
    50931: "glucose", 50813: "lactate", 51222: "hemoglobin", 51265: "platelets",
    51301: "wbc", 50882: "bicarbonate", 50885: "bilirubin", 50910: "ck",
}
URINE_ITEMS = {226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558, 227488, 227489}
RRT_PROCEDURES = {225441, 225802, 225803, 225805, 225809, 225955}
RRT_CHART_NUMERIC = {226499, 224154, 225183, 227438, 224191, 225806, 225807, 228004, 228005, 228006, 224144, 224145, 224153, 226457}
RRT_CHART = RRT_CHART_NUMERIC | {227290, 225965}
RRT_INPUTS = {227536, 227525}
MEDICATIONS = {
    "mannitol": r"(?i)^mannitol(?:\b|$)",
    "hypertonic_saline": r"(?i)(?:sodium chloride|saline|NaCl).*(?:3%|7\.5%|23\.4%)|(?:3%|7\.5%|23\.4%).*(?:sodium chloride|saline|NaCl)",
    "vasopressor": r"(?i)^(?:norepinephrine|epinephrine|phenylephrine|vasopressin|dopamine)(?:\b|$)",
}
LIMITS = {
    "heart_rate": (0, 300), "sbp": (0, 400), "dbp": (0, 300), "map": (0, 300),
    "resp_rate": (0, 70), "spo2": (0, 100.01), "temperature": (10, 50),
    "weight": (20, 350), "gcs_eye": (0, 4.01), "gcs_verbal": (0, 5.01),
    "height": (80, 250),
    "gcs_motor": (0, 6.01), "icp": (-5, 100), "creatinine": (0, 40),
}
# Body-size items may be charted shortly BEFORE ICU intime (e.g. admission weight);
# they are kept within the configured pre-ICU lookback. Other chart items are not.
BODY_SIZE_ITEMS = {226512, 224639, 226707, 226730}
EMPTY_EVENTS = ["subject_id", "hadm_id", "stay_id", "source_hadm_id", "charttime", "storetime", "feature", "value"]


def read_table(root, relative, columns=None):
    return pd.read_csv(Path(root) / relative, usecols=columns, dtype={"icd_code": str}, low_memory=False)


def filtered_chunks(root, relative, key, ids, columns, chunk_size, itemids=None):
    for frame in pd.read_csv(Path(root) / relative, usecols=columns, chunksize=chunk_size, low_memory=False):
        frame = frame.loc[frame[key].isin(ids)]
        if itemids is not None:
            frame = frame.loc[frame.itemid.isin(itemids)]
        if not frame.empty:
            yield frame.copy()


def normalize_numeric(frame, mapping):
    frame = frame.copy()
    frame["feature"] = frame.itemid.map(mapping)
    frame["value"] = pd.to_numeric(frame.valuenum, errors="coerce")
    frame.loc[~np.isfinite(frame.value), "value"] = np.nan
    for name in ["charttime", "storetime"]:
        frame[name] = pd.to_datetime(frame[name], errors="coerce")
    units = frame.valueuom.fillna("").astype(str).str.strip().str.lower()
    creat = frame.feature.eq("creatinine")
    micromolar = units.isin(["umol/l", "µmol/l", "μmol/l"])
    frame.loc[creat & micromolar, "value"] /= 88.4
    frame.loc[creat & ~units.isin(["mg/dl", "umol/l", "µmol/l", "μmol/l"]), "value"] = np.nan
    frame.loc[frame.itemid.eq(223761), "value"] = (frame.loc[frame.itemid.eq(223761), "value"] - 32) / 1.8
    weight = frame.feature.eq("weight")
    frame.loc[weight & units.isin(["lb", "lbs"]), "value"] *= 0.45359237
    frame.loc[weight & ~units.isin(["kg", "lb", "lbs"]), "value"] = np.nan
    height = frame.feature.eq("height")
    frame.loc[height & units.isin(["inch", "inches", "in"]), "value"] *= 2.54
    frame.loc[height & ~units.isin(["cm", "inch", "inches", "in"]), "value"] = np.nan
    for name, (low, high) in LIMITS.items():
        bad = frame.feature.eq(name) & ~frame.value.between(low, high, inclusive="neither")
        frame.loc[bad, "value"] = np.nan
    # GCS verbal value 0 often encodes intubation; never turn it into a normal score.
    return frame.dropna(subset=["feature", "value", "charttime"])


def outpatient_weights(root, limit, lookback_hours, reader=read_table):
    """OMR 'Weight (Lbs)' within the pre-ICU lookback; date-only, so charted/stored at 00:00 of chartdate."""
    columns = ["subject_id", "chartdate", "result_name", "result_value"]
    omr = reader(root, "hosp/omr.csv.gz", columns)
    omr = omr.loc[omr.result_name.eq("Weight (Lbs)") & omr.subject_id.isin(limit.subject_id)].copy()
    omr["charttime"] = pd.to_datetime(omr.chartdate, errors="coerce")
    omr["value"] = pd.to_numeric(omr.result_value, errors="coerce") * 0.45359237
    omr = omr.merge(limit[["subject_id", "hadm_id", "stay_id", "intime"]], on="subject_id", validate="many_to_one")
    omr = omr.loc[(omr.charttime <= omr.intime) & (omr.charttime >= omr.intime - pd.Timedelta(hours=lookback_hours))
                  & omr.value.between(*LIMITS["weight"], inclusive="neither")]
    omr = omr.assign(storetime=omr.charttime, feature="weight", source_hadm_id=np.nan)
    return omr[EMPTY_EVENTS]


def extract_events(root, cohort, config, *, reader=read_table, chunks=filtered_chunks):
    ids = set(cohort.stay_id)
    subjects = set(cohort.subject_id)
    chunksize = config["chunk_size"]
    lab_map = LAB_ITEMS.copy()
    lab_dictionary = reader(root, "hosp/d_labitems.csv.gz")
    for feature, label, fluid in [("myoglobin", "Myoglobin", "Blood"), ("proteinuria", "Protein", "Urine")]:
        selected = lab_dictionary.label.eq(label) & lab_dictionary.fluid.eq(fluid)
        lab_map.update({int(i): feature for i in lab_dictionary.loc[selected, "itemid"]})
    item_dictionary = reader(root, "icu/d_items.csv.gz")
    med_map = {}
    for name, pattern in MEDICATIONS.items():
        for itemid in item_dictionary.loc[item_dictionary.label.str.contains(pattern, na=False, regex=True), "itemid"]:
            med_map[int(itemid)] = name
    limit = cohort[["subject_id", "hadm_id", "stay_id", "intime", "outtime"]].copy()
    limit["end"] = limit.intime + pd.to_timedelta(config["outcome_end_hours"], unit="h")
    def within_stay(frame, time_column, lookback_hours=0):
        """Bound retained chunks; do not keep months of post-horizon events."""
        frame = frame.merge(limit[["stay_id", "intime", "outtime", "end"]], on="stay_id", validate="many_to_one")
        frame[time_column] = pd.to_datetime(frame[time_column], errors="coerce")
        keep = ((frame[time_column] >= frame.intime - pd.Timedelta(hours=lookback_hours))
                & (frame[time_column] <= frame.end) & (frame[time_column] <= frame.outtime))
        return frame.loc[keep].drop(columns=["intime", "outtime", "end"])
    numeric, urine, rrt, meds = [], [], [], []
    labcols = ["subject_id", "hadm_id", "itemid", "charttime", "storetime", "valuenum", "valueuom"]
    for part in chunks(root, "hosp/labevents.csv.gz", "subject_id", subjects, labcols, chunksize, set(lab_map)):
        part = normalize_numeric(part, lab_map)
        part["source_hadm_id"] = part.hadm_id
        # Subject+time linkage permits prior labs with missing hadm_id; one index stay per subject.
        part = part.drop(columns="hadm_id").merge(limit, on="subject_id", validate="many_to_one")
        lower = part.intime - pd.Timedelta(days=7)
        part = part.loc[(part.charttime >= lower) & (part.charttime <= part.end) & (part.charttime <= part.outtime)]
        numeric.append(part[EMPTY_EVENTS])
    chartcols = labcols + ["stay_id", "value"]
    weight_lookback_hours = 24 * config["weight_lookback_days"]
    for part in chunks(root, "icu/chartevents.csv.gz", "stay_id", ids, chartcols, chunksize, set(CHART_ITEMS) | RRT_CHART):
        part = within_stay(part, "charttime", lookback_hours=weight_lookback_hours)
        part = part.merge(limit[["stay_id", "intime"]], on="stay_id", validate="many_to_one")
        part = part.loc[(part.charttime >= part.intime) | part.itemid.isin(BODY_SIZE_ITEMS)].drop(columns="intime")
        part["source_hadm_id"] = part.hadm_id
        times = pd.to_datetime(part.charttime, errors="coerce")
        active = (part.itemid.isin(RRT_CHART_NUMERIC) & pd.to_numeric(part.valuenum, errors="coerce").gt(0))
        active |= part.itemid.eq(227290) & part.value.isin(["CVVH", "CVVHD", "CVVHDF", "SCUF"])
        active |= part.itemid.eq(225965) & part.value.eq("In use")
        rrt.append(pd.DataFrame({"stay_id": part.loc[active, "stay_id"], "charttime": times.loc[active],
                                 "storetime": pd.to_datetime(part.loc[active, "storetime"], errors="coerce")}))
        numeric.append(normalize_numeric(part, CHART_ITEMS)[EMPTY_EVENTS])
    outcols = ["subject_id", "hadm_id", "stay_id", "itemid", "charttime", "storetime", "value", "valueuom"]
    for part in chunks(root, "icu/outputevents.csv.gz", "stay_id", ids, outcols, chunksize, URINE_ITEMS):
        part = within_stay(part, "charttime")
        part["value"] = pd.to_numeric(part.value, errors="coerce")
        valid = part.value.ge(0) & part.valueuom.fillna("").str.lower().eq("ml")
        # Preserve unusable timestamps as coverage barriers, including any one
        # invalid component of an irrigant/output net volume.
        part.loc[~valid, "value"] = np.nan
        part.loc[part.itemid.eq(227488), "value"] *= -1
        for name in ["charttime", "storetime"]:
            part[name] = pd.to_datetime(part[name], errors="coerce")
        urine.append(part.dropna(subset=["charttime"]))
    incols = ["subject_id", "hadm_id", "stay_id", "itemid", "starttime", "endtime", "storetime", "amount", "amountuom", "statusdescription"]
    for part in chunks(root, "icu/inputevents.csv.gz", "stay_id", ids, incols, chunksize):
        part = within_stay(part, "starttime", lookback_hours=168)
        part = part.loc[part.statusdescription.ne("Rewritten") & pd.to_numeric(part.amount, errors="coerce").gt(0)].copy()
        for name in ["starttime", "endtime", "storetime"]:
            part[name] = pd.to_datetime(part[name], errors="coerce")
        rrt.append(part.loc[part.itemid.isin(RRT_INPUTS), ["stay_id", "starttime", "storetime"]].rename(columns={"starttime": "charttime"}))
        part["feature"] = part.itemid.map(med_map)
        # Keep fluids too; only completed administrations are counted before cutoff.
        meds.append(part)
    proccols = ["stay_id", "itemid", "starttime", "endtime", "storetime", "value"]
    ventilation = []
    for part in chunks(root, "icu/procedureevents.csv.gz", "stay_id", ids, proccols, chunksize, RRT_PROCEDURES | {225792}):
        part = within_stay(part, "starttime", lookback_hours=168)
        for name in ["starttime", "endtime", "storetime"]:
            part[name] = pd.to_datetime(part[name], errors="coerce")
        part = part.loc[pd.to_numeric(part.value, errors="coerce").gt(0)]
        rrt.append(part.loc[part.itemid.isin(RRT_PROCEDURES), ["stay_id", "starttime", "storetime"]].rename(columns={"starttime": "charttime"}))
        ventilation.append(part.loc[part.itemid.eq(225792)])
    numeric.append(outpatient_weights(root, limit, weight_lookback_hours, reader))
    def combine(parts, columns):
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    events = combine(numeric, EMPTY_EVENTS)
    # Collapse duplicated source rows, not independent urine volumes at the same time.
    events = events.drop_duplicates().sort_values(["stay_id", "charttime", "storetime"])
    return {
        "numeric": events, "urine": combine(urine, outcols),
        "rrt": combine(rrt, ["stay_id", "charttime", "storetime"]).dropna(subset=["stay_id", "charttime"]).drop_duplicates(),
        "medications": combine(meds, incols + ["feature"]),
        "ventilation": combine(ventilation, proccols),
        "mapping": {"lab": lab_map, "chart": CHART_ITEMS, "medications": med_map},
    }
