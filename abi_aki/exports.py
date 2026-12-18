"""Read-only integrity gate for the frozen BigQuery export (not a full release)."""

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import events as e
from .data_audit import TABLES

FILES = dict(
    cohort="01_cohort",
    chartevents="02_chartevents_expanded",
    labevents="03_labevents_expanded",
    outputevents="04_outputevents",
    inputevents="05_inputevents",
    procedureevents="06_procedureevents",
    omr="07_omr_expanded",
    d_items="d_items_v3.1",
    d_labitems="d_labitems_v3.1",
)
COUNTS = dict(zip(FILES, [9983, 7185474, 614033, 414255, 959498, 4093, 1063]))
OLD = dict(chartevents=6824621, labevents=612188, omr=1033)
IDS = ["subject_id", "hadm_id", "stay_id"]
VENT = {226732, 223849, 229314, 223848}
EXTRA = VENT | {226531}
HISTORY = [
    "has_prior_admission",
    "history_ckd",
    "history_diabetes",
    "history_hypertension",
    "history_hyperlipidemia",
]
TIMES = "intime outtime admittime dischtime deathtime edregtime prediction_time horizon_end".split()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def path(root, name):
    return Path(root) / (FILES[name] + ".csv")


def cohort(root):
    c = pd.read_csv(path(root, "cohort"))
    for t in TIMES:
        c[t] = pd.to_datetime(c[t], format="mixed", errors="raise")
    check(
        c[IDS + ["age", "gender", "race"] + HISTORY].notna().all().all()
        and c.subject_id.is_unique
        and c.stay_id.is_unique,
        "Cohort keys or baseline fields",
    )
    check(
        (c.age > 18).all()
        and c.current_esrd.eq(0).all()
        and c.filter(regex="^abi_").any(axis=1).all()
        and c[HISTORY].isin([0, 1]).all().all(),
        "Candidate criteria",
    )
    check(
        (c.outtime > c.intime).all()
        and (c.prediction_time == c.intime + pd.Timedelta(days=1)).all()
        and (c.horizon_end == c.intime + pd.Timedelta(days=7)).all(),
        "Cohort times",
    )
    return c


def fingerprint(d):
    # Read every field as text so chunk-specific type inference cannot affect equality.
    return pd.util.hash_pandas_object(d, index=False).to_numpy()


def validate(root):
    c = cohort(root)
    b = c.set_index("stay_id")
    b["end"] = b[["outtime", "horizon_end"]].min(axis=1)
    b["enc"] = b[["intime", "admittime", "edregtime"]].min(axis=1)
    items, labs = [
        pd.read_csv(path(root, k)).set_index("itemid", verify_integrity=True)
        for k in ("d_items", "d_labitems")
    ]
    dynamic = labs[
        (labs.label.eq("Myoglobin") & labs.fluid.eq("Blood"))
        | (labs.label.eq("Protein") & labs.fluid.eq("Urine"))
    ]
    allowed = dict(
        chartevents=set(e.CHART_ITEMS) | e.RRT_CHART | EXTRA,
        labevents=set(e.LAB_ITEMS) | set(dynamic.index),
        outputevents=e.URINE_ITEMS,
        procedureevents=e.RRT_PROCEDURES | {225792},
        inputevents=set(items.index[items.linksto.eq("inputevents")]),
    )
    check(
        set(dynamic.label) == {"Myoglobin", "Protein"} and allowed["labevents"] <= set(labs.index),
        "Lab mapping",
    )
    for k, ids in allowed.items():
        if k != "labevents":
            check(items.loc[sorted(ids)].linksto.eq(k).all(), k + " dictionary linkage")
    check("lbs" in items.loc[226531, "label"].lower(), "Pound definition")
    result = dict(
        dataset_version="3.1",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dictionary_provenance="Local v3.1 d_items and d_labitems exports. Release attribution supplied by project, no independent upstream checksum.",
        subset_method="Sorted pandas 64-bit row fingerprints including multiplicity, excluding expanded-only seq_num. File hashes are SHA-256.",
        files={},
    )
    for k in FILES:
        print("Checking", k, flush=True)
        p = path(root, k)
        stat = p.stat()
        info = result["files"][k] = dict(path=str(p.resolve()), bytes=stat.st_size, sha256=digest(p))
        hashes, subset, labids = [], [], []
        missing, units, observed = Counter(), Counter(), Counter()
        for d in pd.read_csv(p, dtype=str, na_filter=False, chunksize=200000):
            info["schema"] = list(d)
            hashes.append(fingerprint(d))
            missing.update(d.eq("").sum().to_dict())
            if k in ("cohort", "d_items", "d_labitems"):
                continue
            required = next(v for key, v in TABLES.items() if key.endswith("/" + k + ".csv.gz"))
            if k == "procedureevents":
                required = required - {"subject_id", "hadm_id"}  # Q06 links by unique stay only.
            check(required <= set(d), k + " schema")
            if k == "omr":
                check(
                    d.result_name.isin(["Weight", "Weight (Lbs)"]).all() and d.seq_num.str.isdigit().all(),
                    "OMR fields",
                )
                t = pd.to_datetime(d.chartdate)
                hi = d.subject_id.astype(int).map(c.set_index("subject_id").intime)
                check(t.between(hi - pd.Timedelta(days=14), hi).all(), "OMR bounds")
                subset.append(fingerprint(d.loc[d.result_name.eq("Weight (Lbs)")].drop(columns="seq_num")))
                continue
            stay = d.stay_id.astype("int64")
            item = d.itemid.astype(int)
            check(item.isin(allowed[k]).all(), k + " unexpected item")
            observed.update(item.value_counts().to_dict())
            for col in ["subject_id", "hadm_id"]:
                if col in d:
                    check(d[col].astype(int).eq(stay.map(b[col])).all(), k + " index linkage")
            for col in ["storetime", "endtime"]:
                if col in d:
                    pd.to_datetime(d[col], format="mixed", errors="raise")
            t = pd.to_datetime(d["charttime" if "charttime" in d else "starttime"], format="mixed")
            start = stay.map(b.intime)
            lo = start
            if k == "chartevents":
                lo = start.where(~item.isin(e.BODY_SIZE_ITEMS | {226531}), start - pd.Timedelta(days=14))
                subset.append(fingerprint(d.loc[~item.isin(EXTRA)]))
            elif k == "labevents":
                labids.append(d.labevent_id.astype("int64").to_numpy())
                pd.to_numeric(d.source_hadm_id.replace("", np.nan), errors="raise")
                lo = start.where(item.ne(50912), stay.map(b.enc)) - pd.Timedelta(days=7)
                subset.append(fingerprint(d.loc[t >= start - pd.Timedelta(days=7)]))
            elif k in ("inputevents", "procedureevents"):
                lo = start - pd.Timedelta(days=7)
                check(
                    pd.to_numeric(d["amount" if k == "inputevents" else "value"]).gt(0).all(),
                    k + " nonpositive",
                )
                if k == "inputevents":
                    check(d.statusdescription.ne("Rewritten").all(), "Rewritten input")
            check(t.between(lo, stay.map(b.end)).all(), k + " temporal bounds")
            for col in ["valueuom", "amountuom", "statusdescription"]:
                if col in d:
                    units.update((d.itemid + " " + col + " " + d[col]).value_counts().to_dict())
            for col in ["valuenum"] + (["value"] if k == "outputevents" else []):
                if col in d:
                    pd.to_numeric(d[col], errors="raise")
        a = np.concatenate(hashes)
        info.update(
            rows=len(a),
            duplicate_rows=len(a) - len(np.unique(a)),
            missing=dict(missing),
            items=dict(observed),
            units_and_status=dict(units),
        )
        check(k not in COUNTS or len(a) == COUNTS[k], k + " row count")
        if labids:
            check(len(np.unique(np.concatenate(labids))) == len(a), "Duplicate lab ID")
        if subset:
            old = p.with_name(p.name.replace("_expanded", ""))
            ref = np.concatenate(
                [fingerprint(x) for x in pd.read_csv(old, dtype=str, na_filter=False, chunksize=200000)]
            )
            actual = np.concatenate(subset)
            check(
                len(actual) == len(ref) == OLD[k] and np.array_equal(np.sort(ref), np.sort(actual)),
                k + " original subset mismatch",
            )
            info["original"] = dict(
                path=str(old.resolve()),
                bytes=old.stat().st_size,
                sha256=digest(old),
                rows=len(ref),
                schema=list(pd.read_csv(old, nrows=0)),
                matched=True,
            )
        check(stat.st_mtime_ns == p.stat().st_mtime_ns, k + " changed during validation")
    result["checks"] = [
        "Unique cohort keys and landmark times",
        "Index linkage including stay-only procedures",
        "Unique lab IDs",
        "Item dictionaries and table linkage",
        "Parsed times and item-specific windows",
        "Measurement fields, units, missingness and duplicate counts",
        "Original subset multiset agreement",
    ]
    result["passed"] = True
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    args.manifest.write_text(json.dumps(validate(args.root), indent=2))
