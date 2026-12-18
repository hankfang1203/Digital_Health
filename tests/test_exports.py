import pandas as pd
import numpy as np
import pytest

from abi_aki import clinical_export as ce
from abi_aki.config import load_config
from abi_aki.events import extract_events
from abi_aki.exports import FILES, path, IDS
from abi_aki.features import build_features, feature_groups
from abi_aki.labels import reference_weight, label_stay, landmark_assessment, build_labels
from abi_aki.synthetic import make_demo
from test_protocol import regular_case, numeric, TIME

H = pd.Timedelta(hours=1)


def test_ventilation():
    rows = [
        (1, 226732, " Endotracheal TUBE ", 24, 24),
        (2, 223849, "SIMV", 1, 25),
        (3, 223848, "Hamilton", 1, 1),
        (4, 229314, "NIV", 1, 1),
        (5, 226732, "BiPap mask", 1, 1),
        (5, 223849, "SIMV", 1, 1),
        (6, 226732, "Tracheostomy tube", 1, 1),
        (7, 226732, "Tracheostomy tube", 1, 1),
        (7, 229314, "ASV", 1, 1),
        (8, 226732, "None", 2, 2),
        (8, 223849, "CMV", 1, 1),
        (9, 223849, "CMV", 25, 1),
        (10, 223849, "CMV", 1, 1),
        (10, 229314, "NIV", 1, 25),
        (11, 223849, "CMV", 1, 1),
        (11, 229314, "NIV", 1, 1),
        (11, 223849, "SIMV", 2, 2),
        (12, 223849, "CMV", 1, np.nan),
    ]
    d = pd.DataFrame(rows, columns=["stay_id", "itemid", "value", "charttime", "storetime"])
    c = pd.DataFrame(dict(stay_id=range(1, 13), intime=0, prediction_time=24))
    t, _ = ce.ventilation(d, c)
    assert set(t.index[t.chart_positive]) == {1, 7, 8, 10, 11}
    assert set(t.index[t.ambiguous.gt(0)]) == {5, 11}


def test_fallback():
    d = pd.DataFrame(dict(valuenum=[154, 0, 154, 154, 1000], valueuom=["lb", "lb", "kg", None, "lbs"]))
    assert ce.pounds(d).notna().tolist() == [True, False, False, False, False]
    assert ce.pounds(d, True)[3] == pytest.approx(154 * 0.45359237)
    w = pd.concat([numeric([0], [70], "fallback_lb"), numeric([2], [80], "weight")], ignore_index=True)
    w.loc[1, "storetime"] = pd.NaT
    assert reference_weight(w, TIME, 14, TIME + 24 * H)[0] == 80
    assert reference_weight(w, TIME, 14, TIME + 24 * H, TIME + 24 * H)[0] == 70
    w.loc[0, "storetime"] = pd.NaT
    assert reference_weight(w, TIME, 14, TIME + 24 * H, TIME + 24 * H)[0] is None


def test_history_and_availability():
    s, n, u, r = regular_case()
    r["storetime"] = r.charttime
    s.edregtime = TIME - 240 * H
    cfg = dict(load_config(), variant="updated_v1")
    h = numeric([-408, -240], [0.5, 1])
    h["source_hadm_id"] = [999, 1]
    x = pd.concat([h, n])
    assert label_stay(s, x, u, r, cfg)["label_status"] == "excluded_preexisting_aki"
    assert label_stay(s, x, u, r, load_config())["label_status"] == "negative"
    assert landmark_assessment(s, x, u, r, cfg)["eligibility_status"] == "preexisting_aki"
    h.loc[1, "storetime"] = TIME + 25 * H
    assert landmark_assessment(s, pd.concat([h, n]), u, r, cfg)["eligibility_status"] == "eligible"
    h.loc[0, "charttime"] -= H
    assert not label_stay(s, pd.concat([h, n]), u, r, cfg)["early_scr"]
    assert label_stay(s, pd.concat([n, numeric([24], [2])]), u, r, cfg)["early_scr"]


def test_export_equivalence(tmp_path):
    root = tmp_path / "release"
    make_demo(root, n=3)
    read = lambda name: pd.read_csv(next(root.glob("*/" + name + ".csv.gz")))
    c = read("icustays").merge(read("admissions")).merge(read("patients"))
    for t in ["intime", "outtime", "admittime", "dischtime", "deathtime"]:
        c[t] = pd.to_datetime(c[t])
    c["prediction_time"] = c.intime + 24 * H
    for k in FILES:
        if k == "cohort":
            continue
        d = read(k)
        if k == "labevents":
            d = d.merge(c[IDS], on=["subject_id", "hadm_id"])
            d["source_hadm_id"] = d.hadm_id
        if k == "chartevents":
            d.to_csv(tmp_path / "02_chartevents.csv", index=False)
            extra = d[d.itemid.eq(226512)].assign(itemid=226531, valuenum=154, valueuom="lbs")
            d = pd.concat([d, extra, extra.assign(itemid=226732, value="Endotracheal tube")])
        d.to_csv(path(tmp_path, k), index=False)
    cfg = load_config("configs/original.json")
    a = extract_events(root, c, cfg)
    b, *_ = ce.load(tmp_path, c, cfg)
    for k in ["numeric", "urine", "rrt", "medications", "ventilation"]:
        pd.testing.assert_frame_equal(
            a[k].reset_index(drop=True), b[k].reset_index(drop=True), check_dtype=False
        )
    pd.testing.assert_frame_equal(build_features(c, a, cfg), build_features(c, b, cfg))
    pd.testing.assert_frame_equal(build_labels(c, a, cfg), build_labels(c, b, cfg))
    assert not set(feature_groups()["advanced"]) & set(
        IDS + ["aki_label", "eligibility_status", "early_scr", "prediction_time"]
    )


def test_strict_predictors_ignore_future_values(tmp_path):
    from abi_aki.cohort import build_cohort

    root = tmp_path / "release"
    make_demo(root, n=2)
    cfg = load_config()
    tables = [
        pd.read_csv(next(root.glob("*/" + k + ".csv.gz")))
        for k in ["patients", "admissions", "icustays", "diagnoses_icd"]
    ]
    c, _ = build_cohort(*tables, cfg)
    ev = extract_events(root, c, cfg)
    expected = build_features(c, ev, cfg)
    first = c.iloc[0]
    cutoff = first.intime + 24 * H
    row = ev["numeric"].iloc[[0]].assign(stay_id=first.stay_id, feature="heart_rate", value=255.0)
    ev["numeric"] = pd.concat(
        [
            ev["numeric"],
            row.assign(charttime=cutoff + H, storetime=cutoff),
            row.assign(charttime=cutoff, storetime=cutoff + H),
            row.assign(charttime=cutoff, storetime=pd.NaT),
        ]
    )
    pd.testing.assert_frame_equal(expected, build_features(c, ev, cfg))


def test_urine_late_value_hidden_but_timestamp_remains():
    from abi_aki.labels import available_urine, urine_intervals

    u = numeric([1, 2, 3], [20, 100, 30], "urine")
    u.loc[1, "storetime"] = TIME + 25 * H

    def intervals(frame):
        return urine_intervals(available_urine(frame, TIME, TIME + 24 * H), TIME, 24, 6)

    assert intervals(u) == [(2.0, 3.0, 30.0)]
    u.loc[1, "value"] = 9999
    assert intervals(u) == [(2.0, 3.0, 30.0)]
    assert intervals(u.drop(index=1)) == [(1.0, 3.0, 30.0)]


def test_original_order_and_fractional_procedure_times(tmp_path):
    """A shuffled expanded export must not change tied last values."""
    root = tmp_path / "release"
    make_demo(root, n=2)
    read = lambda k: pd.read_csv(next(root.glob("*/" + k + ".csv.gz")))
    c = read("icustays").merge(read("admissions")).merge(read("patients"))
    for col in ["intime", "outtime", "dischtime", "admittime", "deathtime"]:
        c[col] = pd.to_datetime(c[col])
    c["prediction_time"] = c.intime + 24 * H
    for k in FILES:
        if k == "cohort":
            continue
        d = read(k)
        if k == "labevents":
            d = d.merge(c[IDS], on=["subject_id", "hadm_id"])
            d["source_hadm_id"] = d.hadm_id
        if k == "chartevents":
            tie = d[d.itemid.eq(220045)].assign(valuenum=111, value="111")
            d = pd.concat([d, tie])
            d.to_csv(tmp_path / "02_chartevents.csv", index=False)
            extra = d[d.itemid.eq(226512)].assign(itemid=226531, valuenum=154, valueuom="lbs")
            d = pd.concat([d.iloc[::-1], extra, extra.assign(itemid=226732, value="None")])
        if k == "procedureevents":
            d = c[IDS].assign(
                itemid=225792,
                value=1,
                starttime=c.intime,
                endtime=c.intime + H,
                storetime=[
                    str(c.prediction_time.iloc[0]),
                    str(c.prediction_time.iloc[1] - pd.Timedelta(microseconds=1)),
                ],
            )
        d.to_csv(path(tmp_path, k), index=False)
    cfg = load_config("configs/original.json")
    events, *_ = ce.load(tmp_path, c, cfg)
    f = build_features(c, events, cfg)
    assert f.heart_rate_last.eq(111).all()
    assert f.ventilation_documented.eq(1).all()
