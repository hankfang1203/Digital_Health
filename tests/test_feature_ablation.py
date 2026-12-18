"""Stage 04 uses only the original development folds. All patients here are fabricated."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from abi_aki.cv_folds import build_folds
from abi_aki.features import feature_groups
from abi_aki.release import build_release, read_csv, read_json
from abi_aki.training import feature_ablation as ablation
from abi_aki.training.ablation_report import audit_ablation, performance_figure
from abi_aki.training.cross_validation import run_cv
from abi_aki.training.data_loader import load_development
from abi_aki.training.evaluation import SCORES
from test_release import save_inputs, synthetic_variants


def protocol():
    return read_json(Path(ablation.CONFIG))["secondary_analyses"]["ablation"]


def test_masks_preserve_order_and_baseline():
    sets = ablation.feature_sets(protocol())
    assert list(sets) == list("ABCDEF")
    assert [len(v) for v in sets.values()] == [178, 9, 172, 176, 170, 173]
    assert sets["A"] == feature_groups()["advanced"]
    assert sets["B"] == feature_groups()["baseline"]
    assert sets["C"] == [c for c in sets["A"] if not c.startswith("creatinine_")]
    assert sets["D"] == [c for c in sets["A"] if c not in ("urine_ml", "urine_covered_hours")]
    assert sets["E"] == [c for c in sets["C"] if c in sets["D"]]
    assert set(sets["A"]) - set(sets["F"]) == {
        "fluid_completed_ml", "vasopressor_use", "ventilation_documented",
        "mannitol_use", "hypertonic_saline_use"}
    with pytest.raises(ValueError, match="ablation groups"):
        ablation.feature_sets(dict(protocol(), D_remove=["urine_ml", "age"]))


def test_deltas_are_fold_paired_before_summary():
    rows = [{"variant": k, "fold": f, **{metric: (f + n * f) / 100 for metric in SCORES}}
            for n, k in enumerate("ABCDEF") for f in range(1, 6)]
    scores = pd.DataFrame(rows).sample(frac=1, random_state=14)
    means, paired, changes = ablation.paired_results(scores)
    assert list(means.index) == list("ABCDEF")
    assert len(paired) == 25
    assert paired.loc[("C", 2), "brier"] == pytest.approx(0.04)
    assert changes.loc["B", "average_precision_mean"] == pytest.approx(0.03)
    assert changes.loc["B", "auroc_std"] == pytest.approx(np.std(np.arange(1, 6) / 100, ddof=1))
    with pytest.raises(ValueError, match="Incomplete"):
        ablation.paired_results(scores.iloc[1:])


def test_chart_shows_actual_fold_means_including_full_advanced():
    values = np.arange(6) / 100
    summary = pd.DataFrame({"average_precision_mean": 0.84 - values, "auroc_mean": 0.73 - values,
                            "brier_mean": 0.19 + values}, index=list("ABCDEF"))
    fig = performance_figure(summary.sample(frac=1, random_state=42))
    try:
        assert len(fig.axes) == 3
        assert [t.get_text() for t in fig.texts if len(t.get_text()) == 1] == list("ABCDEF")
        for ax, metric in zip(fig.axes, SCORES):
            assert not ax.collections
            assert len(ax.patches) == 6
            expected = summary[f"{metric}_mean"]
            np.testing.assert_allclose([bar.get_width() for bar in ax.patches], expected)
            assert [t.get_text() for t in ax.texts[1:]] == [f"{v:.4f}" for v in expected]
            left, right = ax.get_xlim()
            assert 0 < left < expected.min() < expected.max() < right < 1
            assert right - left < 2 * (expected.max() - expected.min())
            assert all(bar.get_x() == 0 for bar in ax.patches)
    finally:
        plt.close(fig)


def test_reference_gate_and_replay(tmp_path, monkeypatch):
    pytest.importorskip("xgboost")
    root = tmp_path / "data/mimiciv_3_1"
    frames = synthetic_variants()
    for frame in frames.values():
        frame["race"] = "example"
        for col in ("creatinine_mean", "urine_ml", "vasopressor_use"):
            frame[col] = frame.subject_id % 5
            frame.loc[frame.subject_id % 13 == 0, col] = np.nan
    save_inputs(root, frames)
    build_release(root, "v1")
    release = root / "releases/v1"
    build_folds(release)
    original = load_development(release.parent, {"release": "v1", "variant": "updated_v1"})
    settings = {"params": {"n_estimators": 2}, "seed": 42, "threads": 1, "ablation": protocol()}
    scores, oof = run_cv(original, {**settings, "models": {"xgboost": settings["params"]}},
                         tmp_path / "reference")
    reference = oof[["subject_id", "fold", "aki_label", "xgboost"]].rename(columns={"xgboost": "probability"})
    # No all-patient assignment table, test data or stage 03 artifacts are available to 04.
    (release / "split_assignments.csv").rename(tmp_path / "assignments.csv")
    for directory in ("split", "transformed"):
        (release / "updated_v1" / directory / "test.csv").rename(tmp_path / f"{directory}.csv")
    dev = ablation.saved_development(release.parent, original.provenance)
    pd.testing.assert_series_equal(dev.folds, original.folds, check_names=False)
    monkeypatch.setattr(ablation, "verified_inputs", lambda _: (settings, dev, reference, scores))
    value = reference.at[0, "probability"]
    reference.at[0, "probability"] = value / 2
    with pytest.raises(ValueError, match="exact trial 35 prediction"):
        ablation.run_ablation(tmp_path, "synthetic")
    assert not (tmp_path / "experiments" / ablation.STAGE / "synthetic").exists()
    reference.at[0, "probability"] = value
    out = ablation.run_ablation(tmp_path, "synthetic")
    assert len(list(out.glob("*/models/*.joblib"))) == 30
    assert len(read_csv(out / "paired_fold_deltas.csv")) == 25
    folds, summary, paired, changes = audit_ablation(out)
    assert (len(folds), len(summary), len(paired), len(changes)) == (30, 6, 25, 5)
    plot = performance_figure(summary)
    assert len(plot.axes) == 3
    plt.close(plot)
    for key in "ABCDEF":
        data = read_csv(out / key / "oof_predictions.csv")
        assert data.drop(columns="probability").equals(reference.drop(columns="probability"))
        for fold in read_json(out / key / "features.json")["folds"].values():
            for field, present in [("creatinine_mean", "ADF"), ("urine_ml", "ACF"),
                                   ("vasopressor_use", "ACDE")]:
                assert (field in fold["columns"]) == (key in present)
                assert (field + "__missing" in fold["columns"]) == (key in present)
    assert ablation.run_ablation(tmp_path, "synthetic", reuse=True) == out
    with pytest.raises(FileExistsError):
        ablation.run_ablation(tmp_path, "synthetic")
    (out / "B/oof_predictions.csv").write_text("modified")
    with pytest.raises(ValueError, match="checksum"):
        ablation.run_ablation(tmp_path, "synthetic", reuse=True)
    (dev.folder / "fold_assignments.csv").write_text("modified")
    with pytest.raises(ValueError, match="assignments changed"):
        ablation.saved_development(release.parent, original.provenance)
