"""Synthetic, fit-free checks for Step 06."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from abi_aki.data_audit import write_json
from abi_aki.release import file_checksums
from abi_aki.training import interpretation as it


def test_signed_grouping_and_gain():
    prep = SimpleNamespace(numeric_=["weight", "volume"], categorical_=["race"],
                           kept_=["weight", "volume", "race"],
                           encoder_=SimpleNamespace(categories_=[["B", "A"]]),
                           get_feature_names_out=lambda: np.array(
                               ["weight", "volume", "weight__missing", "volume__missing", "race_B", "race_A"]))
    mapping = it.column_map(prep)
    terms = np.array([[3, 0, -2, 0, 2, -1], [-1, 0, 1, 0, -3, 1]], dtype=float)
    net = it.aggregate_shap(terms, mapping)
    np.testing.assert_array_equal(net.sum(axis=1), terms.sum(axis=1))
    result = it.rank_importance(net, mapping.assign(total_gain=[6, 0, 1, 0, 3, 2]))
    assert result.loc["weight", "mean_abs_shap"] == 0.5
    assert result.loc["race", "mean_abs_shap"] == 1.5
    assert result.loc["race", "total_gain"] == 5
    assert result.loc["weight", "gain_rank"] == result.loc["race", "shap_rank"] == 1
    assert result.loc["volume", "total_gain"] == 0
    with pytest.raises(ValueError, match="width"):
        it.aggregate_shap(np.c_[terms, [2, 2]], mapping)


def test_sparse_bins_and_ties():
    x = [0] + [1] * 5 + [7] * 5 + [8, np.nan]
    binned = it.dependence(x, range(len(x)), 10, 3)
    assert binned.patients.tolist() == [6, 6]
    assert binned.median_value.tolist() == [1, 7]
    assert binned.mean_shap.tolist() == [2.5, 8.5]
    values = it.dependence([4] * 6 + [np.nan] * 3, np.ones(9), 10, 3)
    assert values.patients.tolist() == [6, 3] and values.bin.tolist() == [1, 0]
    assert it.dependence([1, 2, np.nan], np.ones(3), 10, 3).empty
    with pytest.raises(ValueError):
        it.dependence(x, x, 10, 1)


def test_group_union_avoids_double_counting():
    plan = {"C_remove": ["creatinine_mean", "creatinine_slope"], "D_remove": ["urine_ml"],
            "F_remove": ["mannitol_use"]}
    net = pd.DataFrame({"creatinine_mean": [-1, 1], "urine_ml": [1, -1], "mannitol_use": [0, 0]})
    deltas = pd.DataFrame({"average_precision_mean": [-.1, -.2, -.3, -.4]}, index=list("CDEF"))
    groups = it.clinical_groups(net, plan, deltas).set_index("variant")
    assert groups.at["C", "mean_abs_shap"] == groups.at["D", "mean_abs_shap"] == 1
    assert groups.at["E", "mean_abs_shap"] == 0 and groups.at["E", "delta_ap"] == -.3


def test_fold_contrasts_and_signs():
    prep = SimpleNamespace(numeric_=["age", "history_ckd"], lower_={"history_ckd": 0},
                           upper_={"history_ckd": 0.75}, scaler_=SimpleNamespace(scale_=[15, 0.25]),
                           get_feature_names_out=lambda: np.array(["age", "history_ckd", "age__missing",
                                                                  "history_ckd__missing", "gender_M", "gender_F"]))
    pipe = {"preprocess": prep, "model": SimpleNamespace(coef_=np.array([[2, 1, -1, 0, -0.5, 1.5]]))}
    table = it.coefficients(pipe)
    values = table.set_index("feature").beta
    assert values["age"] == 2 and values["history_ckd"] == 3 and values["age__missing"] == -1
    assert values["gender"] == 2
    summary = it.summarize_lr(pd.concat([table, table.assign(beta=-table.beta)]))
    assert summary.odds_ratio.eq(1).all()
    assert summary.set_index("feature").at["history_ckd__missing", "zero"] == 2


def test_coefficient_plot_uses_lr_magnitudes_and_matches_shap_by_feature():
    import matplotlib.pyplot as plt

    from abi_aki.training.interpretation_report import lr_magnitude_figure

    median = np.array([0.2, 0.9, -0.4])
    tables = {
        "lr_summary": pd.DataFrame({"feature": ["age", "flag", "urine_ml"], "median": median,
                                    "contrast": ["1 SD", "indicator", "1 SD"], "odds_ratio": np.exp(median)}),
        "importance": pd.DataFrame({"feature": ["age", "flag", "urine_ml"], "shap_rank": [1, 2, 3]}),
    }
    fig = lr_magnitude_figure(tables)
    try:
        ax = fig.axes[0]
        np.testing.assert_allclose([bar.get_width() for bar in ax.patches], [0.4, 0.2])
        assert [tick.get_text() for tick in ax.get_yticklabels()] == ["Recorded urine volume", "Age"]
        assert [text.get_text() for text in ax.texts] == [
            "1", "−0.4000", "0.6703", "3", "2", "+0.2000", "1.2214", "1"]
        negative, positive = (bar.get_facecolor() for bar in ax.patches)
        assert negative[2] > negative[0] and positive[0] > positive[2]
    finally:
        plt.close(fig)


def test_aggregate_reuse_without_data_or_models(tmp_path, monkeypatch):
    out = tmp_path / "experiments" / it.STAGE / "synthetic"
    out.mkdir(parents=True)
    (out / "check.csv").write_text("value\n1\n")
    monkeypatch.setattr(it, "sources", lambda root: ({"settings": {}}, None, None, None, None))
    monkeypatch.setattr(it, "saved_development", lambda *args: pytest.fail("read development data"))
    monkeypatch.setattr(it.joblib, "load", lambda *args: pytest.fail("opened model"))
    write_json(out / "manifest.json", {"settings": {}, "stage": it.STAGE, "run_id": "synthetic",
                                      "fits": 0, "test_prediction_passes": 0,
                                      "file_checksums": file_checksums(out)})
    with pytest.raises(FileExistsError):
        it.run_interpretation(tmp_path, "synthetic")
    assert it.run_interpretation(tmp_path, "synthetic", reuse=True) == out
    (out / "check.csv").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        it.run_interpretation(tmp_path, "synthetic", reuse=True)
    with pytest.raises(ValueError, match="Invalid run ID"):
        it.run_interpretation(tmp_path, "../bad")
