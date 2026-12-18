"""Exercise the whole search on synthetic development folds with test CSVs absent."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from abi_aki.data_audit import write_json
from abi_aki.release import read_csv, read_json
from abi_aki.training.evaluation import SCORES, summarize
from abi_aki.training.fixed_settings import run_fixed_settings
from test_fixed_settings import study  # Reuse the synthetic release fixture.

pytest.importorskip("optuna")
from abi_aki.training.tuning import CONFIG, best_trial, run_tuning
from abi_aki.training.tuning_report import audit_trials, search_figure
from abi_aki.training.selection import rank_candidates, run_selection


def test_full_precision_then_brier():
    rows = [
        {"trial": 0, "average_precision_mean": 0.82, "brier_mean": 0.1},
        {"trial": 1, "average_precision_mean": 0.820000000001, "brier_mean": 0.3},
        {"trial": 2, "average_precision_mean": 0.820000000001, "brier_mean": 0.2},
    ]
    assert best_trial(rows)["trial"] == 2


def test_missing_source_is_never_trained(tmp_path):
    write_json(tmp_path / CONFIG, read_json(Path(CONFIG)))
    with pytest.raises(FileNotFoundError, match="fixed-settings manifest"):
        run_tuning(tmp_path, "missing")
    with pytest.raises(FileNotFoundError, match="Missing tuning run"):
        run_selection(tmp_path, "missing", tuning_id="missing")
    assert not (tmp_path / "experiments").exists()


def test_selection_uses_full_precision_and_keeps_fixed_eligible():
    candidates = pd.DataFrame([
        ("lr", "fixed", 0.82, 0.1), ("lr", "tuned", 0.81999999999, 0.01),
        ("rf", "fixed", 0.82, 0.2), ("rf", "tuned", 0.82, 0.09),
    ], columns=["model", "setting", "average_precision_mean", "brier_mean"])
    board = rank_candidates(candidates)
    assert list(board.index) == ["rf", "lr"]
    assert list(board.setting) == ["tuned", "fixed"]


def test_four_studies_and_saved_replay(tmp_path, study):
    pytest.importorskip("xgboost")
    pytest.importorskip("catboost")
    fixed = run_fixed_settings(tmp_path, "synthetic")
    config = read_json(Path(CONFIG))
    config.update(fixed_run="synthetic", startup_trials=1)
    models = config["models"]
    for spec in models.values():
        spec["trials"] = 2
    models["rf"]["fixed"]["n_estimators"] = 4
    for name, key in [("xgboost", "n_estimators"), ("catboost", "iterations")]:
        models[name]["space"][key] = {"type": "int", "low": 2, "high": 4}
    write_json(tmp_path / CONFIG, config)
    out = run_tuning(tmp_path, "synthetic")
    record = read_json(out / "manifest.json")
    assert record["data"] == read_json(fixed / "manifest.json")["data"]
    assert record["thresholds"] is None and record["data"]["test_overlap"] == 0
    assert (record["trials"], record["search_fits"], record["refit_fits"]) == (8, 40, 20)
    trials, summary, best_params = audit_trials(out)
    folds = read_csv(out / "trial_fold_metrics.csv")
    reference = read_csv(fixed / "summary_metrics.csv").set_index("model")
    chart = search_figure(trials, reference, record["best_trials"])
    assert len(chart.axes) == len(summary) == 4
    plt.close(chart)
    assert len(trials) == 8 and len(folds) == 40
    grid = [json.loads(p)["C"] for p in trials.loc[trials.model.eq("lr"), "params"]]
    assert sorted(grid) == models["lr"]["C"]
    for name in models:
        history = trials.loc[trials.model.eq(name)]
        assert len(history) == 2
        for row in history.to_dict("records"):
            scores = folds.loc[folds.model.eq(name) & folds.trial.eq(row["trial"])]
            assert scores.fold.tolist() == [1, 2, 3, 4, 5]
            for metric, value in summarize(scores).loc[name].items():
                assert row[metric] == value
        winner = best_trial(history.to_dict("records"))
        assert record["best_trials"][name] == winner["trial"]
        assert best_params[name] == json.loads(winner["params"])
        expected = folds.loc[folds.model.eq(name) & folds.trial.eq(winner["trial"])]
        saved = read_csv(out / name / "fold_metrics.csv")
        pd.testing.assert_frame_equal(saved[SCORES], expected[SCORES].reset_index(drop=True), check_exact=True)
        keys = ["subject_id", "fold", "aki_label"]
        pd.testing.assert_frame_equal(read_csv(out / name / "oof_predictions.csv")[keys],
                                      read_csv(fixed / name / "oof_predictions.csv")[keys])
        assert len(list((out / name / "models").glob("*.joblib"))) == 5

    assert run_tuning(tmp_path, "synthetic", reuse=True) == out
    result = run_selection(tmp_path, "selection", tuning_id="synthetic")
    chosen = read_json(result / "selection.json")
    board = read_csv(result / "leaderboard.csv")
    assert len(board) == 4 and len(read_csv(result / "comparison.csv")) == 8
    assert chosen["primary_model"] == board.iloc[0].model
    assert chosen["setting"] == board.iloc[0].setting
    diagnostic = read_csv(result / "oof_diagnostics.csv")
    assert diagnostic.frozen.sum() == 1
    assert diagnostic.loc[diagnostic.frozen, "threshold"].item() == chosen["threshold"]
    preds = read_csv(tmp_path / chosen["oof_path"])
    def youden(cutoff):
        flag = preds.probability.ge(cutoff)
        return flag[preds.aki_label.eq(1)].mean() - flag[preds.aki_label.eq(0)].mean()
    assert youden(chosen["threshold"]) == pytest.approx(max(map(youden, preds.probability)))
    assert len(list((result / "figures").glob("*.png"))) == 4
    assert run_selection(tmp_path, "selection", tuning_id="synthetic", reuse=True) == result
    other = board.iloc[1]
    decision = {"primary_model": other.model, "setting": other.setting, "reason": "Synthetic review",
                "tuning_manifest_sha256": read_json(result / "manifest.json")["tuning_manifest_sha256"],
                "trial": record["best_trials"][other.model] if other.setting == "tuned" else None}
    revised = run_selection(tmp_path, "revised", tuning_id="synthetic", decision=decision)
    updated = read_json(revised / "selection.json")
    assert updated["primary_model"] == other.model and updated["ap_leader"] == chosen["primary_model"]
    assert updated["threshold"] == diagnostic.loc[diagnostic.model.eq(other.model), "threshold"].item()
    assert updated["post_hoc_decision"] == decision
    pd.testing.assert_frame_equal(board, read_csv(revised / "leaderboard.csv"))
    assert read_csv(revised / "oof_diagnostics.csv").query("frozen").model.tolist() == [other.model]
    with pytest.raises(ValueError, match="inputs changed"):
        run_selection(tmp_path, "revised", tuning_id="synthetic", reuse=True)
    with pytest.raises(ValueError, match="another tuning run"):
        run_selection(tmp_path, "different", tuning_id="synthetic",
                      decision=dict(decision, tuning_manifest_sha256="different"))
    with pytest.raises(ValueError, match="trial differs"):
        run_selection(tmp_path, "wrong-trial", tuning_id="synthetic", decision=dict(decision, trial=-1))
    with pytest.raises(FileExistsError):
        run_selection(tmp_path, "selection", tuning_id="synthetic")
    (result / "selection.json").write_text("modified")
    with pytest.raises(ValueError, match="checksum"):
        run_selection(tmp_path, "selection", tuning_id="synthetic", reuse=True)
    with pytest.raises(FileExistsError):
        run_tuning(tmp_path, "synthetic")
    config["sampler_seed"] += 1
    write_json(tmp_path / CONFIG, config)
    with pytest.raises(ValueError, match="inputs changed"):
        run_tuning(tmp_path, "synthetic", reuse=True)
    config["sampler_seed"] -= 1
    write_json(tmp_path / CONFIG, config)
    (out / "trials.csv").write_text("modified")
    with pytest.raises(ValueError, match="checksum"):
        run_tuning(tmp_path, "synthetic", reuse=True)
    (fixed / "summary_metrics.csv").write_text("modified")
    with pytest.raises(ValueError, match="checksum"):
        run_tuning(tmp_path, "new-run")
    assert not (out.parent / "new-run").exists()
