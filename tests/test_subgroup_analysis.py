"""Synthetic checks for Step 05. No patient data or fitted models required."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from abi_aki.data_audit import write_json
from abi_aki.exports import digest
from abi_aki.release import read_csv, read_json
from abi_aki.training import subgroup_analysis as sg
from abi_aki.training.subgroup_report import (
    classification_figure, composition_figure, interval_table, score_figure,
)


@pytest.fixture
def example():
    pred = pd.DataFrame({"subject_id": range(8), "aki_label": [0, 1] * 4,
                         "probability": [0.8, 0.7, 0.1, 0.9, 0.3, 0.4, 0.2, 0.3],
                         "predicted_positive": [1, 1, 0, 1, 0, 0, 0, 0]})
    cohort = pd.DataFrame({"subject_id": range(8), "age": [64, 65, 70, 30, 29, 66, 51, 72],
                           "gender": list("MFFMFMFM"), "history_ckd": [1, 1, 0, 0] * 2,
                           "abi_tbi": [1, 1, 0, 0] * 2, "abi_subarachnoid": [0, 1, 1, 0] * 2,
                           "abi_intracerebral": [0, 0, 1, 1] * 2, "abi_ischemic_stroke": [0, 1, 1, 0] * 2})
    return pred, cohort.iloc[::-1].copy()


def test_linkage_and_original_flags(example):
    pred, cohort = example
    rows = sg.link_membership(pred, cohort, 8, 0.7)
    assert list(rows.age[:2]) == [64, 65]
    assert rows.predicted_positive.iloc[1] == 1 and "subject_id" not in rows
    with pytest.raises(ValueError, match="cutoff"):
        sg.link_membership(pred, cohort, 8, 0.70000001)
    with pytest.raises(ValueError, match="Duplicate"):
        sg.link_membership(pred, pd.concat([cohort, cohort]), 8, 0.7)
    with pytest.raises(ValueError, match="Incomplete"):
        sg.link_membership(pred, cohort.iloc[1:], 8, 0.7)
    with pytest.raises(ValueError, match="subgroup values"):
        sg.link_membership(pred, cohort.assign(history_ckd=2), 8, 0.7)


def test_missing_membership_overlap_and_boundary(example):
    pred, cohort = example
    cohort.loc[2, ["history_ckd", "gender", "age", "abi_tbi"]] = np.nan
    rows = sg.link_membership(pred, cohort, 8, 0.7)
    groups = {label: mask for _, label, mask in sg.memberships(rows)}
    assert len(groups) == 10
    assert groups["Under 65"].iloc[0] and groups["65 or older"].iloc[1]
    assert groups["TBI"].iloc[1] and groups["SAH"].iloc[1]
    assert not any(groups[k].iloc[2] for k in list(groups)[:7])
    assert groups["SAH"].iloc[2]
    _, _, audit = sg.analyze(rows, {"method": "patient percentile 95%", "iterations": 5, "seed": 42})
    assert audit["missing_by_field"]["age"] == audit["incomplete_abi"] == 1
    assert audit["multiple_flags"] == 3


def test_denominators_and_patient_resampling(example):
    pred, _ = example
    result, bounds = sg.bootstrap_group(pred, np.random.default_rng(42), 40)
    assert result["sensitivity"] == 0.5 and result["specificity"] == 0.75
    indices = np.random.default_rng(42).integers(8, size=(40, 8))
    errors = (pred.probability.to_numpy() - pred.aki_label.to_numpy()) ** 2
    brier = next(r for r in bounds if r["metric"] == "brier")
    np.testing.assert_allclose([brier["lower_95"], brier["upper_95"]],
                               np.quantile(errors[indices].mean(axis=1), [0.025, 0.975]))
    for y in (0, 1):
        part = pred.loc[pred.aki_label.eq(y)]
        _, bounds = sg.bootstrap_group(part, np.random.default_rng(42), 20)
        valid = {r["metric"]: r["valid_draws"] for r in bounds}
        assert valid["auroc"] == valid["average_precision"] == 0
        assert valid["prevalence"] == valid["brier"] == 20
        assert valid["sensitivity"] == 20 * y and valid["specificity"] == 20 * (1 - y)
    _, empty = sg.bootstrap_group(pred.iloc[:0], np.random.default_rng(42), 4)
    assert all(row["valid_draws"] == 0 and np.isnan(row["estimate"]) for row in empty)


def test_synthetic_run_without_model_or_release(example, tmp_path):
    pred, cohort = example
    plan = read_json(Path(sg.PROTOCOL))
    plan["expected_test_patients"] = len(pred)
    plan["bootstrap"]["iterations"] = 8
    write_json(tmp_path / sg.PROTOCOL, plan)
    source = tmp_path / "experiments/03_final_evaluation/run_001"
    source.mkdir(parents=True)
    membership = tmp_path / sg.COHORT
    membership.parent.mkdir(parents=True)
    cohort.to_csv(membership, index=False)
    pred.to_csv(source / "test_predictions.csv", index=False)
    pd.Series(sg.measure(*sg.arrays(pred)), name="estimate").rename_axis("metric").to_csv(
        source / "test_metrics.csv")
    write_json(source / "manifest.json", {
        "config": plan, "test_prediction_passes": 1, "test_patients": len(pred), "test_overlap": 0,
        "data": {"variant": "updated_v1"}, "file_checksums": sg.file_checksums(source),
        "selection": {"primary_model": "xgboost", "trial": 35, "setting": "tuned", "threshold": 0.7}})
    write_json(tmp_path / sg.CONFIG, {"source_run": "03_final_evaluation/run_001",
                                     "source_manifest_sha256": digest(source / "manifest.json"),
                                     "cohort_sha256": digest(membership)})
    out = sg.run_subgroups(tmp_path, "synthetic")
    scores, bounds = [read_csv(out / name) for name in ("subgroups.csv", "intervals.csv")]
    assert len(scores) == 10 and len(bounds) == 60
    assert not any("subject_id" in p.read_text() for p in out.iterdir())
    assert interval_table(bounds, sg.METRICS).shape == (10, 6)
    for plot, n in [(composition_figure, 20), (score_figure, 30), (classification_figure, 20)]:
        fig = plot(scores)
        assert sum(len(ax.patches) for ax in fig.axes) == n
        plt.close(fig)
    with pytest.raises(FileExistsError):
        sg.run_subgroups(tmp_path, "synthetic")
    (source / "test_predictions.csv").write_text("altered")
    with pytest.raises(ValueError, match="Checksum"):
        sg.run_subgroups(tmp_path, "changed")
    membership.rename(tmp_path / "removed.csv")
    assert sg.run_subgroups(tmp_path, "synthetic", reuse=True) == out
    (out / "subgroups.csv").write_text("altered")
    with pytest.raises(ValueError, match="checksum"):
        sg.run_subgroups(tmp_path, "synthetic", reuse=True)
