"""Test the one-time evaluation on a fabricated release only."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from abi_aki.analysis import metrics
from abi_aki.data_audit import write_json
from abi_aki.release import TARGET, read_csv, read_json
from abi_aki.training import final_evaluation as final
from abi_aki.training.data_loader import load_development
from abi_aki.training.final_report import interval_table, performance
from test_fixed_settings import study

BOOT = {"iterations": 35, "seed": 42, "method": "patient percentile 95%"}


def test_frozen_cutoff_metrics_and_patient_resampling():
    rng = np.random.default_rng(7)
    p = np.linspace(0.1, 0.9, 100)
    y = rng.binomial(1, p)
    cutoff = p[51]
    observed = performance(y, p, cutoff)
    expected = metrics(y, p, cutoff)
    for key in observed.keys() & expected.keys():
        assert observed[key] == pytest.approx(expected[key], abs=1e-8)
    assert observed["flagged_fraction"] == 0.49
    assert observed["balanced_accuracy"] == (expected["sensitivity"] + expected["specificity"]) / 2
    fitted = expit(observed["calibration_intercept"] + observed["calibration_slope"] * logit(p))
    assert fitted.mean() == pytest.approx(y.mean())
    table = interval_table(y, p, cutoff, **BOOT)
    pd.testing.assert_frame_equal(table, interval_table(y, p, cutoff, **BOOT))
    draws = np.random.default_rng(42).integers(len(y), size=(35, 100))
    bounds = np.quantile(((p[draws] - y[draws])**2).mean(axis=1), [0.025, 0.975])
    np.testing.assert_allclose(table.loc["brier", ["lower_95", "upper_95"]], bounds)
    assert table.valid_draws.eq(35).all()


def test_unestimable_diagnostics():
    y = np.array([0, 0, 1, 1])
    scores = performance(y, [0.1, 0.3, 0.5, 0.7], 0.8)
    assert np.isnan(scores["ppv"]) and np.isnan(scores["calibration_slope"])
    assert scores["sensitivity"] == 0 and scores["specificity"] == 1
    with pytest.raises(ValueError, match="Invalid probabilities"):
        interval_table(y, [0, 1, 1, np.nan], 0.5, **BOOT)


def test_membership_guards(tmp_path, study):
    releases, config = study
    dev = load_development(releases, config)
    assignments = read_csv(releases / "v1/split_assignments.csv")
    test = read_csv(tmp_path / "split.csv")
    final.check_test_rows(test, assignments, dev, len(test))
    duplicate = test.copy()
    duplicate.loc[1, "subject_id"] = test.subject_id.iloc[0]
    with pytest.raises(ValueError, match="one complete"):
        final.check_test_rows(duplicate, assignments, dev, len(test))
    overlap = test.copy()
    overlap.loc[0, "subject_id"] = dev.rows.subject_id.iloc[0]
    with pytest.raises(ValueError, match="overlap"):
        final.check_test_rows(overlap, assignments, dev, len(test))
    assignments.loc[assignments.split.eq("test"), "split"] = "train"
    with pytest.raises(ValueError, match="disagrees"):
        final.check_test_rows(test, assignments, dev, len(test))


def test_preflight_rejects_decision_change(tmp_path):
    config = read_json(Path(final.CONFIG))
    path = tmp_path / "experiments" / config["selection_run"]
    write_json(path / "manifest.json", {"changed": True})
    with pytest.raises(ValueError, match="frozen decision"):
        final.verify_selection(tmp_path, config)


def test_evaluate_once_and_resume_report(tmp_path, study, monkeypatch):
    pytest.importorskip("xgboost")
    releases, settings = study
    dev = load_development(releases, settings)
    trial = {"params": settings["models"]["xgboost"], "seed": 42, "threads": 1, "threshold": 0.5}
    test = releases / "v1/updated_v1/split/test.csv"
    (tmp_path / "split.csv").rename(test)
    config = {"expected_test_patients": len(read_csv(test)), "bootstrap": BOOT}
    write_json(tmp_path / final.CONFIG, config)
    monkeypatch.setattr(final, "verify_selection", lambda *args: (trial, dev))
    with pytest.raises(FileNotFoundError, match="disabled"):
        final.run_final_evaluation(tmp_path)
    report = final.save_report
    def interrupt(*args):
        raise RuntimeError("Simulated interrupted report")
    monkeypatch.setattr(final, "save_report", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        final.run_final_evaluation(tmp_path, evaluate_once=True)
    test.rename(tmp_path / "scored.csv")
    monkeypatch.setattr(final, "save_report", report)
    monkeypatch.setattr(final, "score_once", lambda *args: pytest.fail("Repeated scoring"))
    out = final.run_final_evaluation(tmp_path)
    with pytest.raises(FileExistsError):
        final.run_final_evaluation(tmp_path, evaluate_once=True)
    assert final.run_final_evaluation(tmp_path) == out
    meta = read_json(out / "feature_metadata.json")
    assert meta["fit_rows"] == len(dev.rows)
    assert meta["numeric_median_before_clipping"]["age"] == dev.rows.age.median()
    model = joblib.load(out / "model.joblib")
    assert model["threshold"] == trial["threshold"] and TARGET not in model["features"]
    n = config["expected_test_patients"]
    assert read_csv(out / "calibration.csv").patients.sum() == n
    assert read_csv(out / "confusion_matrix.csv").iloc[:, 1:].values.sum() == n
    assert len(list((out / "figures").glob("*.png"))) == 4
    (out / final.PREDICTIONS).write_text("damaged")
    with pytest.raises(ValueError, match="checksum changed"):
        final.run_final_evaluation(tmp_path)
