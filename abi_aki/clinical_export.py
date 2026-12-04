"""Additional evidence for the v3.1 export. Keep audit fields outside feature groups."""

import numpy as np
import pandas as pd

from . import events as e
from .exports import VENT, check, path

MODES = {
    226732: {"endotracheal tube"},
    223849: set(
        "cmv/assist/autoflow|cpap/psv|cmv/assist|psv/sbt|mmv/psv/autoflow|cpap/psv+apnvol|cmv/autoflow|simv/psv/autoflow|prvc/ac|mmv/psv|cpap/pps|apv (cmv)|cpap/psv+apnpres|cmv|pcv+assist|aprv|simv/psv|vol/ac|simv/pres|pres/ac|mmv/autoflow|mmv|pcv+|simv".split(
            "|"
        )
    ),
    229314: {"apv (cmv)", "asv", "p-cmv", "(s) cmv", "apv (simv)", "vs", "aprv"},
}
CONFLICT_DEVICES = set(
    "none|nasal cannula|face tent|high flow nasal cannula|non-rebreather|oxymizer|medium conc mask|bipap mask|cpap mask|venti mask|trach mask|t-piece|hfnc".split(
        "|"
    )
)


def ventilation(raw, c):
    d = raw.merge(c[["stay_id", "intime", "prediction_time"]], on="stay_id", validate="many_to_one")
    d["timely"] = d.charttime.between(d.intime, d.prediction_time) & d.storetime.le(d.prediction_time)
    v = d.value.fillna("").str.lower().str.split().str.join(" ")
    d["category"] = v
    d["positive"] = False
    for item, values in MODES.items():
        d.loc[d.itemid.eq(item) & v.isin(values), "positive"] = True
    d["opposed"] = (d.itemid.eq(226732) & v.isin(CONFLICT_DEVICES)) | (
        d.itemid.isin([223849, 229314]) & v.isin(["niv", "niv-st", "ncpap-ps"])
    )
    d["trach"] = d.itemid.eq(226732) & v.eq("tracheostomy tube")
    d["mode"] = d.positive & d.itemid.ne(226732)
    d["role"] = np.select(
        [d.positive, d.opposed, d.trach, d.itemid.eq(223848)],
        ["positive", "conflicting support", "tracheostomy", "type only"],
        "insufficient",
    )
    freq = d.groupby(["itemid", "category", "role", "timely"]).size().reset_index(name="rows")
    t = d[d.timely].groupby(["stay_id", "charttime"])[["positive", "opposed", "trach", "mode"]].any()
    t["ambiguous"] = t.positive & (t.opposed | (t.trach & ~t["mode"]))
    t["chart_positive"] = t.positive & ~t.ambiguous
    t["trach_mode"] = t.trach & t["mode"] & ~t.opposed
    return t.groupby(level=0).agg(
        chart_positive=("chart_positive", "max"),
        ambiguous=("ambiguous", "sum"),
        trach_mode=("trach_mode", "sum"),
    ), freq


def pounds(d, allow_blank=False):
    unit = d.valueuom.fillna("").str.strip().str.lower()
    valid = unit.isin(["lb", "lbs", "lb.", "lbs.", "pound", "pounds"]) | (allow_blank & unit.eq(""))
    kg = pd.to_numeric(d.valuenum, errors="coerce") * 0.45359237
    return kg.where(valid & kg.between(*e.LIMITS["weight"], inclusive="neither"))


def weight_audit(raw):
    w = raw[raw.itemid.eq(226531)].copy()
    ref = e.normalize_numeric(raw[raw.itemid.isin([226512, 224639])], e.CHART_ITEMS)
    w["kg"] = pounds(w, True)
    pairs = pd.merge_asof(
        w.dropna(subset=["kg"]).sort_values("charttime"),
        ref[["stay_id", "charttime", "value"]].rename(columns={"value": "ref"}).sort_values("charttime"),
        by="stay_id",
        on="charttime",
        direction="nearest",
        tolerance=pd.Timedelta(hours=24),
    ).dropna(subset=["ref"])
    delta = (pairs.kg - pairs.ref).abs()
    # Frozen audit decision for these exports only. Fail closed on incompatible new evidence.
    blank = w.valueuom.fillna("").str.strip().eq("")
    if blank.any():
        check(
            len(pairs) > 0 and delta.median() < (pairs.valuenum - pairs.ref).abs().median(),
            "Reassess missing pound units before use",
        )
    audit = dict(
        rows=len(w),
        blank_units=int(blank.sum()),
        units=w.valueuom.fillna("(blank)").value_counts().to_dict(),
        raw_lb=w.valuenum.describe().to_dict(),
        valid=int(w.kg.notna().sum()),
        paired_rows=len(delta),
        paired_stays=pairs.stay_id.nunique(),
        absolute_kg_difference=delta.describe().to_dict(),
        conflicting_units=int(
            (
                ~blank
                & pounds(w).isna()
                & w.kg.isna()
                & ~w.valueuom.str.lower().isin(["lb", "lbs", "lb.", "lbs.", "pound", "pounds"])
            ).sum()
        ),
        discordant_ties=int(w.groupby(["stay_id", "charttime"]).kg.nunique().gt(1).sum()),
    )
    return w.assign(feature="fallback_lb", value=w.kg, source_hadm_id=w.hadm_id).dropna(subset=["value"])[
        e.EMPTY_EVENTS
    ], audit


def load(root, c, cfg):
    """Adapt export columns at the reader boundary. Reuse all release cleaning and deduplication."""
    extra = []
    history = []
    b = c.set_index("stay_id")

    def read(_, relative, columns=None):
        name = relative.split("/")[-1].split(".")[0]
        return pd.read_csv(path(root, name), usecols=columns, low_memory=False)

    def chunks(_, relative, key, ids, columns, chunk_size, itemids=None):
        name = relative.split("/")[-1].split(".")[0]
        for d in pd.read_csv(
            path(root, name), chunksize=chunk_size, low_memory=False, keep_default_na=False, na_values=[""]
        ):
            for col in ["charttime", "starttime", "endtime", "storetime"]:
                if col in d:
                    d[col] = pd.to_datetime(d[col], format="mixed")
            if name == "chartevents":
                extra.append(d[d.itemid.isin(VENT | {226531, 226512, 224639})].copy())
            if name == "labevents":
                earlier = d.charttime < d.stay_id.map(b.intime) - pd.Timedelta(days=7)
                history.append(e.normalize_numeric(d[earlier], {50912: "creatinine"})[e.EMPTY_EVENTS])
                d = d.loc[~earlier].copy()
                d["hadm_id"] = d.source_hadm_id
            if itemids is not None:
                d = d[d.itemid.isin(itemids)]
            # The same chart rows arrived in different orders. The reference
            # takes the last tied value in input order, so replay the old order
            # after the manifest proves equality including multiplicity.
            if name != "chartevents":
                yield d[columns].copy()
        if name == "chartevents":
            old = path(root, name).with_name("02_chartevents.csv")
            for d in pd.read_csv(old, chunksize=chunk_size, low_memory=False):
                for col in ["charttime", "storetime"]:
                    d[col] = pd.to_datetime(d[col], format="mixed")
                yield d.loc[d.itemid.isin(itemids), columns].copy()

    events = e.extract_events(root, c, cfg, reader=read, chunks=chunks)
    raw = pd.concat(extra, ignore_index=True)
    flags, freq = ventilation(raw[raw.itemid.isin(VENT)], c)
    fallback, audit = weight_audit(raw)
    hist = pd.concat(history, ignore_index=True)
    diag = flags.reindex(b.index, fill_value=0).astype(int)
    diag["extra_creatinine"] = hist.groupby("stay_id").size().reindex(b.index, fill_value=0)
    v = events["ventilation"].join(b[["intime", "prediction_time"]], on="stay_id")
    v = v[v.starttime.le(v.prediction_time) & v.endtime.ge(v.intime)]
    diag["retro_hours"] = ((v.endtime - v.starttime) / pd.Timedelta(hours=1)).groupby(v.stay_id).max()
    if cfg["variant"] == "updated_v1":
        events["numeric"] = (
            pd.concat([events["numeric"], fallback, hist], ignore_index=True)
            .drop_duplicates()
            .sort_values(["stay_id", "charttime", "storetime"])
        )
    return events, diag, freq, audit


def audit_availability(c, events, cfg, f, y):
    """Diagnostic replay only. Remove unavailable urine rows entirely and compare."""
    from .features import build_features

    u = events["urine"]
    cutoff = u.stay_id.map(c.set_index("stay_id").prediction_time)
    hidden = u.charttime.le(cutoff) & ~u.storetime.le(cutoff)
    audit = pd.DataFrame(index=c.set_index("stay_id").index)
    audit["unavailable_urine_rows"] = u[hidden].groupby("stay_id").size().reindex(audit.index, fill_value=0)
    changed = ["urine_ml", "urine_covered_hours", "eligibility_status"]
    for k in changed:
        audit["replay_changed_" + k] = False
    sub = c[c.stay_id.isin(u.loc[hidden, "stay_id"])]
    if len(sub):
        replay = build_features(sub, dict(events, urine=u[~hidden]), cfg).set_index("stay_id")
        before = f.set_index("stay_id").loc[replay.index]
        for k in changed:
            same = (
                np.isclose(before[k], replay[k], equal_nan=True)
                if k != "eligibility_status"
                else before[k].eq(replay[k])
            )
            audit.loc[replay.index, "replay_changed_" + k] = ~same
    # Attribute the original selected value without changing ordering or tie behavior.
    numeric = events["numeric"]
    weights = {i: g for i, g in numeric[numeric.feature.eq("weight")].groupby("stay_id")}
    strict = f.set_index("stay_id").admission_weight_source
    retrospective = y.set_index("stay_id").weight_source
    for stay in c.itertuples():
        end = min(t for t in [stay.horizon_end, stay.outtime, stay.dischtime, stay.deathtime] if pd.notna(t))
        for name, source in [
            ("strict", strict[stay.stay_id]),
            ("retrospective", retrospective[stay.stay_id]),
        ]:
            origin = "missing" if source == "missing" else "226531"
            if source in ["pre_icu", "icu"]:
                z = weights[stay.stay_id]
                if name == "strict":
                    z = z[z.charttime.le(stay.prediction_time) & z.storetime.le(stay.prediction_time)]
                else:
                    z = z[z.charttime.le(end)]
                z = z[z.charttime.ge(stay.intime - pd.Timedelta(days=cfg["weight_lookback_days"]))]
                row = (
                    z[z.charttime.le(stay.intime)].sort_values("charttime").iloc[-1]
                    if source == "pre_icu"
                    else z.sort_values("charttime").iloc[0]
                )
                origin = "OMR" if pd.isna(row.source_hadm_id) else "original chart"
            audit.loc[stay.stay_id, name + "_origin"] = origin
    return audit
