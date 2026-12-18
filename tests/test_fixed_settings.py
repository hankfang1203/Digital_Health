"""Fabricated patients only. These tests do not open any real release."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from abi_aki.cv_folds import build_folds
from abi_aki.data_audit import write_json
from abi_aki.release import build_release, read_csv, read_json
from abi_aki.training.fixed_settings import CONFIG, run_fixed_settings
from abi_aki.training.data_loader import load_development, native_inputs
from abi_aki.training.evaluation import decision_curve, summarize, validate_oof
from test_release import save_inputs, synthetic_variants


@pytest.fixture
def study(tmp_path):
    frames = synthetic_variants()
    for frame in frames.values():
        frame["race"] = np.where(frame.subject_id % 3 == 0, "test a", "test b")
    root = tmp_path / "data/mimiciv_3_1"
    save_inputs(root, frames)
    build_release(root, "v1")
    release = root / "releases/v1"
    # The experiment must succeed with both test tables physically absent.
    for subdir in ("split", "transformed"):
        (release / "updated_v1" / subdir / "test.csv").rename(tmp_path / f"{subdir}.csv")
    build_folds(release)
    config = read_json(Path(CONFIG))
    config["models"]["rf"]["n_estimators"] = 3
    config["models"]["xgboost"]["n_estimators"] = 3
    config["models"]["catboost"]["iterations"] = 3
    config["threads"] = 1
    write_json(tmp_path / CONFIG, config)
    return root / "releases", config


def test_native_categories_and_assignment_guard(study):
    releases, config = study
    dev = load_development(releases, config)
    _, parts, processor, tables = next(dev.iter_folds())
    tail = parts["validation"]
    tail.loc[0, "race"] = "unseen"
    prep, inputs = native_inputs(parts, processor, tables)
    assert inputs["validation"].loc[0, "race"] == "unseen"
    assert list(inputs["train"]) == ["age", "age__missing", "gender", "race"]
    assert set(prep.feature_names_in_) == set(dev.predictors)
    path = dev.folder / "fold_assignments.csv"
    data = read_csv(path)
    data.loc[0, "validation_fold"] = 0
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="membership"):
        load_development(releases, config)


def test_saved_table_corruption_is_detected(study):
    dev = load_development(*study)
    path = dev.folder / "fold_1/split+transformed/validation.csv"
    data = read_csv(path)
    data.loc[0, "age"] += 1
    data.to_csv(path, index=False)
    with pytest.raises(AssertionError):
        next(dev.iter_folds())


def test_oof_and_decision_curve():
    frame = pd.DataFrame({"subject_id": [10, 11], "fold": [1, 2], "aki_label": [0, 1],
                          "lr": [0.25, 0.75]})
    with pytest.raises(ValueError, match="patients"):
        validate_oof(frame.iloc[::-1].reset_index(drop=True), frame, ["lr"])
    with pytest.raises(ValueError, match="probabilities"):
        validate_oof(frame.assign(lr=[np.nan, 0.3]), frame, ["lr"])
    half = decision_curve(frame, ["lr"]).set_index("threshold").loc[0.5]
    assert half.lr == 0.5 and half.monitor_all == half.monitor_none == 0
    summary = summarize(pd.DataFrame({"model": ["a", "a", "b", "b"],
                                      "average_precision": [0.6, 0.8, 0.7, 0.7],
                                      "auroc": [0.5] * 4, "brier": [0.2, 0.2, 0.1, 0.1]}))
    assert list(summary.index) == ["b", "a"]


def test_synthetic_fixed_settings_and_reuse(tmp_path, study):
    pytest.importorskip("xgboost")
    pytest.importorskip("catboost")
    out = run_fixed_settings(tmp_path, "synthetic")
    manifest = read_json(out / "manifest.json")
    assert manifest["fits"] == 20 and manifest["data"]["test_overlap"] == 0
    assert len(list(out.glob("*/models/*.joblib"))) == 20
    assert len(list(out.glob("figures/*.png"))) == 4
    for name in study[1]["models"]:
        predictions = read_csv(out / name / "oof_predictions.csv")
        assert predictions.subject_id.is_unique
        assert len(predictions) == manifest["data"]["n_development"]
        assert predictions.probability.between(0, 1).all()
    assert run_fixed_settings(tmp_path, "synthetic", reuse=True) == out
    with pytest.raises(FileExistsError):
        run_fixed_settings(tmp_path, "synthetic")
    (out / "summary_metrics.csv").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        run_fixed_settings(tmp_path, "synthetic", reuse=True)
