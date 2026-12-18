"""Run the frozen export protocol, leaving statistical processing to a later phase."""

from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import distributions
from pathlib import Path
import shutil
import platform
import shlex
import sys

import numpy as np
import pandas as pd

from . import clinical_export as clinical
from .config import load_config, PREPROCESS_KEYS
from .data_audit import write_json
from .exports import IDS, HISTORY, check, cohort, digest, validate, path
from .features import build_features, feature_groups
from .labels import build_labels
from .readiness import assess_training_data, require_trainable


def batch(c, events, cfg, history_ids):
    f = build_features(c, events, cfg)
    y = build_labels(c, events, cfg)
    # Re-evaluate only histories that differ, holding the fallback fixed.
    sub = c[c.stay_id.isin(history_ids)]
    counter = pd.DataFrame()
    if len(sub) and cfg["variant"] == "updated_v1":
        limited = dict(cfg, variant="original")
        g = build_features(sub, events, limited)
        z = build_labels(sub, events, limited)
        counter = g[["stay_id", "eligibility_status", "eligibility_reason_codes"]].merge(
            z[["stay_id", "label_status", "label_reason_codes"]], on="stay_id", validate="one_to_one"
        )
    return f, y, counter, clinical.audit_availability(c, events, cfg, f, y).reset_index()


def calculate(c, events, cfg, diag):
    # Partition by stay only for execution. Every stay keeps its entire timeline.
    batches = c.stay_id.mod(48)
    groups = {k: dict(tuple(v.groupby(v.stay_id.mod(48)))) for k, v in events.items() if k != "mapping"}
    history_ids = set(diag.index[diag.extra_creatinine.gt(0)])
    jobs = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, part in c.groupby(batches):
            tables = {k: g.get(i, events[k].iloc[:0]) for k, g in groups.items()}
            jobs.append(pool.submit(batch, part, dict(tables, mapping=events["mapping"]), cfg, history_ids))
        results = []
        for i, job in enumerate(jobs, 1):
            results.append(job.result())
            print("Completed", i, "of", len(jobs), flush=True)
    return [pd.concat(parts, ignore_index=True) for parts in zip(*results)]


def final_table(c, f, y, cfg):
    groups = feature_groups()
    cols = groups["advanced"]
    check(
        cols == groups["baseline"] + groups["dynamic_only"]
        and len(cols) == len(set(cols))
        and not set(cols).intersection(
            IDS + list(y) + ["eligibility_status", "eligibility_reason_codes", "prediction_time"]
        ),
        "Invalid predictor whitelist",
    )
    keys = c[IDS].sort_values("stay_id").reset_index(drop=True)
    for frame in [f, y]:
        check(
            keys.equals(frame[IDS].sort_values("stay_id").reset_index(drop=True)),
            "Index identifiers disagree",
        )
    static = ["age", "gender", "race"] + HISTORY
    check(
        c.set_index("stay_id")[static].sort_index().equals(f.set_index("stay_id")[static].sort_index()),
        "Static mismatch",
    )
    usable, ready = assess_training_data(f, y, cfg["training_baseline"])
    require_trainable(ready)
    expected = set(y.loc[y.label_status.isin(["negative", "positive"]), "stay_id"]) & set(
        f.loc[f.eligibility_status.isin(["eligible", "unknown_baseline"]), "stay_id"]
    )
    final = keys.merge(usable[IDS + cols + ["aki_label"]], on=IDS, validate="one_to_one")
    check(
        set(final.stay_id) == expected and final.subject_id.is_unique and final.aki_label.isin([0, 1]).all(),
        "Incorrect supervised membership",
    )
    check(np.isfinite(final.select_dtypes("number").fillna(0)).all().all(), "Nonfinite predictor")
    return final, ready


def run(cfg, out):
    defaults = load_config()
    check(
        cfg["variant"] in ["original", "updated_v1"]
        and cfg["dataset_version"] == "3.1"
        and all(
            cfg[k] == defaults[k]
            for k in PREPROCESS_KEYS + ["missing_fraction_limit"]
            if k not in ["data_root", "dataset_version"]
        ),
        "Unsupported export protocol",
    )
    check(not out.exists() or not any(out.iterdir()), "Choose an empty output directory")
    meta, inter, reports = [out / x for x in ["metadata", "intermediate", "reports"]]
    for p in [meta, inter, reports]:
        p.mkdir(parents=True, exist_ok=True)
    write_json(meta / "status.json", dict(status="incomplete"))
    root = cfg["data_root"]
    manifest = validate(root)
    write_json(meta / "export_manifest.json", manifest)
    c = cohort(root)
    print("Normalizing events", flush=True)
    events, diag, freq, audit = clinical.load(root, c, cfg)
    f, y, counter, timing = calculate(c, events, cfg, diag)
    diag = diag.join(timing.set_index("stay_id"), validate="one_to_one")
    for item in manifest["files"].values():
        for source in [item] + ([item["original"]] if "original" in item else []):
            check(digest(Path(source["path"])) == source["sha256"], "Input changed")
    y = c[IDS].merge(y, on="stay_id", validate="one_to_one")
    diag["procedure_positive"] = f.set_index("stay_id").ventilation_documented
    if cfg["variant"] == "updated_v1":
        f["ventilation_documented"] = np.maximum(f.ventilation_documented, f.stay_id.map(diag.chart_positive))
    final, ready = final_table(c, f, y, cfg)
    elig = f[
        IDS
        + ["prediction_time", "eligibility_status", "eligibility_reason_codes"]
        + [k for k in f if k.startswith("at_prediction_")]
    ]
    for name, frame in dict(
        cohort=c, features=f, labels=y, eligibility=elig, diagnostics=diag.reset_index()
    ).items():
        frame.to_csv(inter / (name + ".csv"), index=False)
    if len(counter):
        counter.to_csv(inter / "without_extended_history_changed_inputs.csv", index=False)
    write_json(meta / "ventilation_categories.json", freq.to_dict("records"))
    final.to_csv(out / "preprocessed_data.csv", index=False)
    pd.testing.assert_frame_equal(final, pd.read_csv(out / "preprocessed_data.csv"), check_dtype=False)
    mapping = dict(
        events["mapping"],
        ventilation={k: sorted(v) for k, v in clinical.MODES.items()},
        conflicting_devices=sorted(clinical.CONFLICT_DEVICES),
        fallback_lb=226531,
        original_chart_ids=sorted(set(clinical.e.CHART_ITEMS) | clinical.e.RRT_CHART),
        urine=sorted(clinical.e.URINE_ITEMS),
        rrt_procedures=sorted(clinical.e.RRT_PROCEDURES),
        rrt_inputs=sorted(clinical.e.RRT_INPUTS),
        rrt_chart=sorted(clinical.e.RRT_CHART),
    )
    for name, table_names in [
        ("d_items", ["chartevents", "inputevents", "procedureevents", "outputevents"]),
        ("d_labitems", ["labevents"]),
    ]:
        dictionary = pd.read_csv(path(root, name))
        ids = {int(i) for key in table_names for i in manifest["files"][key]["items"]}
        mapping[name] = dictionary.loc[dictionary.itemid.isin(ids), ["itemid", "label"]].to_dict("records")
    provenance = dict(
        command=shlex.join([".venv/bin/python", *sys.argv]),
        python=platform.python_version(),
        packages={d.metadata["Name"]: d.version for d in distributions()},
        sources={
            str(p): digest(p)
            for p in [
                Path("preprocess.py"),
                *Path("abi_aki").glob("*.py"),
                *Path("sql").glob("*.sql"),
                *Path("tests").glob("*.py"),
                Path("abi_aki/default_config.json"),
                Path("requirements-preprocessing.lock"),
            ]
        },
    )
    for name, value in dict(
        config=cfg,
        feature_groups=feature_groups(),
        item_mapping=mapping,
        training_readiness=ready,
        weight_audit=audit,
        execution=provenance,
        data_status=dict(ready=True, scope="Validated v3.1 cohort exports only"),
    ).items():
        write_json(meta / (name + ".json"), value)
    # Keep legacy CSV readers usable on sync providers without symbolic links.
    for name in ["features.csv", "labels.csv", "cohort.csv", "eligibility.csv"]:
        shutil.copyfile(inter / name, out / name)
    from .export_reports import individual

    individual(out)
