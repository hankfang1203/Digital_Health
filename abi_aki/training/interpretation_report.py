"""Aggregate-only tables and figures for the interpretation notebook."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter
from matplotlib.transforms import blended_transform_factory

from ..exports import check
from ..release import read_csv, read_json

INK, MUTED, BLUE, TEAL, RUST = "#142E46", "#52677B", "#2864AF", "#087F80", "#B6501D"
GRID = "#E1EAF1"
LABELS = {
    "admission_weight_kg": "Admission weight", "urine_covered_hours": "Urine coverage",
    "urine_ml": "Recorded urine volume", "fluid_completed_ml": "Completed fluid volume",
    "gcs_verbal_last": "GCS verbal · last", "age": "Age", "spo2_mean": "SpO₂ · mean",
    "gcs_motor_mean": "GCS motor · mean", "dbp_mean": "Diastolic BP · mean", "spo2_std": "SpO₂ · SD",
    "resp_rate_mean": "Respiratory rate · mean", "gcs_verbal_max": "GCS verbal · max",
    "bicarbonate_mean": "Bicarbonate · mean", "heart_rate_std": "Heart rate · SD",
    "sbp_max": "Systolic BP · max", "gcs_verbal_mean": "GCS verbal · mean",
    "creatinine_last": "Creatinine · last", "dbp_slope": "Diastolic BP · slope",
    "temperature_slope": "Temperature · slope", "history_ckd": "Documented CKD",
    "vasopressor_use": "Vasopressor use", "gender": "Recorded sex", "urine_ml__missing": "Urine missing",
    "dbp_min": "Diastolic BP · min", "gcs_verbal_slope": "GCS verbal · slope",
    "gcs_motor_max": "GCS motor · max", "spo2_min": "SpO₂ · min",
}
GROUPS = {"C": "Creatinine", "D": "Urine volume + coverage", "E": "Creatinine + urine",
          "F": "Treatment records"}


def label(name):
    return LABELS.get(name, name.replace("_", " ").capitalize())


def load_results(run):
    """Reconcile the published summaries with fold and encoded-column tables."""
    record = read_json(run / "manifest.json")
    cfg = record["settings"]
    tables = {name: read_csv(run / f"{name}.csv") for name in
              ("importance", "groups", "dependence", "encoded", "fold_ranks", "lr_summary", "lr_folds")}
    importance = tables["importance"].set_index("feature", verify_integrity=True)
    encoded = tables["encoded"]
    check(len(encoded) == record["final"]["encoded"] and len(importance) == record["final"]["retained"],
          "Unexpected feature count")
    gains = encoded.groupby("feature").total_gain.sum().loc[importance.index]
    np.testing.assert_allclose(gains, importance.total_gain)
    np.testing.assert_allclose(gains / gains.sum(), importance.gain_share)
    for value, rank in [("mean_abs_shap", "shap_rank"), ("total_gain", "gain_rank")]:
        np.testing.assert_array_equal(importance[value].rank(ascending=False, method="min"), importance[rank])
    ranks = tables["fold_ranks"].pivot(index="feature", columns="fold", values="shap_rank")
    ranks = ranks.loc[importance.index]
    for key, series in [("top_k", ranks.le(cfg["top_k"]).sum(axis=1)), ("median_rank", ranks.median(axis=1)),
                        ("best_rank", ranks.min(axis=1)), ("worst_rank", ranks.max(axis=1))]:
        np.testing.assert_array_equal(importance[key], series)
    lr = tables["lr_summary"].set_index("feature", verify_integrity=True)
    beta = tables["lr_folds"].pivot(index="feature", columns="fold", values="beta").loc[lr.index]
    for key, series in [("median", beta.median(axis=1)), ("low", beta.min(axis=1)),
                        ("high", beta.max(axis=1)), ("positive", beta.gt(0).sum(axis=1)),
                        ("negative", beta.lt(0).sum(axis=1)), ("folds", beta.count(axis=1))]:
        np.testing.assert_allclose(lr[key], series)
    np.testing.assert_allclose(lr.odds_ratio, np.exp(lr["median"]))
    bins = tables["dependence"]
    check(bins.patients.ge(cfg["min_bin_size"]).all() and set(bins.feature) == set(cfg["dependence"])
          and not bins.duplicated(["feature", "bin"]).any(), "Invalid dependence bins")
    return tables


def canvas(title, subtitle, size, panels=1, *, left=0.25, bottom=0.14, top=0.82, right=0.97, space=0.26):
    fig, axes = plt.subplots(1, panels, figsize=size, squeeze=False, facecolor="white")
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=space)
    fig.text(0.025, 1 - 0.38 / size[1], title, color=INK, fontsize=17, weight="bold")
    fig.text(0.025, 1 - 0.68 / size[1], subtitle, color=MUTED, fontsize=10.5)
    for ax in axes[0]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=0.8)
    return fig, axes[0]


def bars(ax, values, names, color, fmt=".4f"):
    y = np.arange(len(values))
    ax.set(yticks=y, yticklabels=names, ylim=(len(y) - 0.5, -0.5))
    ax.set_xlim(0, max(values) * 1.23)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.barh(y, values, height=0.6, color=color)
    for i, value in enumerate(values):
        ax.annotate(format(value, fmt), (value, i), xytext=(6, 0), textcoords="offset points",
                    color=INK, fontsize=10, va="center", weight="semibold")


def importance_figure(data):
    top = data["importance"].head(15)
    fig, (ax,) = canvas("Which predictors move the AKI score most?",
                        "Frozen XGBoost  ·  2,201 development patients  ·  Top 15 of 121 retained predictors",
                        (10.6, 7.2), left=0.27, top=0.865, bottom=0.12)
    bars(ax, top.mean_abs_shap, top.feature.map(label), BLUE)
    ax.set_xlabel("Mean absolute SHAP contribution (log-odds)", color=INK, labelpad=9)
    return fig


def groups_figure(data):
    table = data["groups"].set_index("variant").loc[list(GROUPS)]
    fig, (ax, other) = canvas("How much do related predictors contribute together?",
                              "Each row uses the same features for both panels. The combined group overlaps the first two rows.",
                              (12, 4.4), 2, top=0.67, bottom=0.18, left=0.25, space=0.15)
    names = [f"{k}   {v}" for k, v in GROUPS.items()]
    bars(ax, table.mean_abs_shap, names, TEAL)
    bars(other, -table.delta_ap, [""] * len(names), RUST)
    ax.set_title("Step 06  ·  Mean absolute group SHAP", color=INK, size=11, weight="bold", pad=14)
    other.set_title("Step 04  ·  AP loss after removal", color=INK, size=11, weight="bold", pad=14)
    ax.set_xlabel("Log-odds in the frozen model", color=MUTED, labelpad=8)
    other.set_xlabel("Full minus reduced model, five-fold mean", color=MUTED, labelpad=8)
    return fig


def dependence_figure(data):
    table = data["dependence"]
    fig, axes = canvas("When do measurements raise or lower the score?",
                       "Each point shows one group average. Positive contributions raise predicted AKI log-odds. Vertical scales differ.",
                       (13.2, 5.2), 3, left=0.069, top=0.69, bottom=0.27, space=0.31)
    fields = [("urine_covered_hours", "Hours covered"), ("urine_ml", "Volume (mL)"),
              ("creatinine_last", "Creatinine (mg/dL)")]
    for ax, (name, unit) in zip(axes, fields):
        rows = table.loc[table.feature.eq(name)]
        obs = rows.loc[rows.bin.gt(0)].sort_values("median_value")
        missing = rows.loc[rows.bin.eq(0)]
        ax.grid(False)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.axhline(0, color=MUTED, lw=1, ls="--")
        ax.plot(obs.median_value, obs.mean_shap, color=BLUE, lw=1.8, marker="o", ms=6,
                markeredgecolor="white", markeredgewidth=0.8)
        ax.margins(x=0.06, y=0.14)
        ax.set_title(label(name), size=12, color=INK, weight="bold", pad=12)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlabel(f"{unit}  ·  bin median", color=INK, labelpad=8)
        text = f"{len(obs)} bins  ·  n = {obs.patients.sum():,} observed"
        if len(missing):
            text += f"\nMissing (n = {missing.patients.item()})   {missing.mean_shap.item():+.4f}"
        ax.text(0.5, -0.4, text, va="top", ha="center", color=MUTED, size=9.5, transform=ax.transAxes)
    axes[0].set_ylabel("Mean signed SHAP (log-odds)", color=INK, labelpad=9)
    return fig


def gain_figure(data):
    table = data["importance"]
    top = table.loc[(table.shap_rank <= 10) | (table.gain_rank <= 10)]
    fig, (ax, other) = canvas("Do SHAP and split gain rank the same features highly?",
                              "Top 10 by either measure, ordered by SHAP. Gain is the share of training improvement from a predictor’s splits.",
                              (12.8, 6.8), 2, left=0.23, top=0.78, bottom=0.1, space=0.14)
    bars(ax, top.mean_abs_shap, top.feature.map(label), BLUE)
    bars(other, top.gain_share, [""] * len(top), TEAL, ".4%")
    other.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title("Mean absolute SHAP  ·  log-odds", color=INK, weight="bold", size=11, pad=14)
    other.set_title("Share of total gain", color=INK, weight="bold", size=11, pad=14)
    return fig


def stability_figure(data):
    top = data["importance"].head(15)
    ranks = data["fold_ranks"].pivot(index="feature", columns="fold", values="shap_rank").loc[top.feature]
    fig, (ax,) = canvas("How stable are the top 15 across validation folds?",
                        "Rows follow the final model’s ranking. Each fold uses its own saved model and validation patients.",
                        (10.9, 7.3), left=0.27, top=0.8, bottom=0.08, right=0.85)
    scale = LinearSegmentedColormap.from_list("ranks", ["#075D68", "#248F91", "#A5DCD7", "#E4F3F1"])
    ax.grid(False)
    ax.imshow(np.ma.masked_greater(ranks.to_numpy(), 15), cmap=scale, aspect="auto", vmin=1, vmax=15)
    ax.set_facecolor("#F2F4F7")
    for (i, j), rank in np.ndenumerate(ranks.to_numpy()):
        ax.text(j, i, str(rank), color="white" if rank <= 6 else INK if rank <= 15 else MUTED,
                va="center", ha="center", weight="semibold", size=10)
    for i, count in enumerate(top.top_k):
        ax.text(1.096, i, f"{count} / 5", transform=ax.get_yaxis_transform(), ha="center",
                va="center", color=TEAL if count == 5 else INK, weight="semibold")
    for i in np.arange(0.5, len(top) - 1):
        ax.axhline(i, color="white", lw=2)
    for j in np.arange(0.5, 4):
        ax.axvline(j, color="white", lw=2)
    ax.set_xticks(range(5), [f"Fold {k}" for k in ranks.columns])
    ax.set_yticks(range(len(top)), top.feature.map(label))
    ax.xaxis.tick_top()
    ax.text(1.096, 1.023, "Top 15", transform=ax.transAxes, ha="center", color=MUTED, size=10)
    fig.text(0.026, 0.023, "Darker cells indicate higher ranks. Gray cells fall outside the top 15.",
             color=MUTED, size=10)
    return fig


def top_continuous_coefficients(data):
    """Rank one-SD terms by the magnitude of the signed median across saved fits."""
    lr = data["lr_summary"]
    continuous = lr.loc[lr.contrast.eq("1 SD")]
    return continuous.loc[continuous["median"].abs().nlargest(10).index]


def lr_magnitude_figure(data):
    top = top_continuous_coefficients(data)
    ranks = data["importance"].set_index("feature").loc[top.feature, "shap_rank"]
    fig, (ax,) = canvas("Which predictors have the largest logistic regression coefficients?",
                        "Top 10 continuous predictors by absolute median coefficient across five saved fits",
                        (12.2, 6.8), left=0.237, right=0.653, top=0.754, bottom=0.163)
    red, blue = "#B32B3B", "#1855A1"
    scale = LinearSegmentedColormap.from_list("direction", [blue, "#FFFFFF", red], N=257)
    beta = top["median"].to_numpy()
    largest = max(abs(beta).max(), 1e-8)
    y = np.arange(len(top))
    ax.barh(y, abs(beta), height=0.60, color=scale(0.5 + 0.5 * beta / largest))
    ax.set(yticks=y, yticklabels=top.feature.map(label), ylim=(len(y) - 0.5, -0.5), xlim=(0, largest * 1.045))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.set_xlabel("Absolute median β per 1 SD increase", color=INK, labelpad=9)
    fig.text(0.025, 0.837, "+   Higher predicted AKI odds", color=red, weight="bold", size=10.5)
    fig.text(0.266, 0.837, "−   Lower predicted AKI odds", color=blue, weight="bold", size=10.5)
    columns = [(0.043, "LR rank"), (0.722, "Median β"), (0.832, "Odds ratio"), (0.934, "SHAP rank")]
    for x, title in columns:
        fig.text(x, 0.781, title, ha="center", color=MUTED, size=10, weight="semibold")
    table_coords = blended_transform_factory(fig.transFigure, ax.transData)
    for i, (row, rank) in enumerate(zip(top.itertuples(), ranks)):
        values = (str(i + 1), f"{row.median:+.4f}".replace("-", "−"), f"{row.odds_ratio:.4f}", str(rank))
        direction = red if row.median > 0 else blue if row.median < 0 else INK
        for (x, _), value, color in zip(columns, values, (INK, direction, INK, INK)):
            ax.text(x, i, value, transform=table_coords,
                    ha="center", va="center", color=color, weight="semibold", size=10.5)
    fig.text(0.025, 0.035, "Odds ratios hold other inputs fixed. SHAP ranks cover all 121 predictors in the frozen XGBoost model.",
             color=MUTED, size=10)
    return fig


def lr_figure(data):
    top = top_continuous_coefficients(data).sort_values("median", ascending=False)
    fig, (ax,) = canvas("Which continuous predictors have the largest coefficients?",
                        "Tuned logistic regression  ·  Median and range across five saved fits  ·  One training-fold SD per predictor",
                        (11.3, 6.3), left=0.26, top=0.83, bottom=0.19)
    y = np.arange(len(top))
    colors = [RUST if v > 0 else BLUE for v in top["median"]]
    ax.axvline(0, color=MUTED, lw=1)
    ax.hlines(y, top.low, top.high, color=colors, linewidth=3)
    ax.scatter(top["median"], y, s=75, c=colors, edgecolors="white", zorder=3)
    left, right = top.low.min(), top.high.max()
    pad = (right - left) * 0.15
    ax.set(yticks=y, yticklabels=top.feature.map(label), ylim=(len(top)-0.5, -0.5),
           xlim=(left - pad, right + pad))
    for i, row in enumerate(top.itertuples()):
        positive = row.median >= 0
        ax.annotate(f"{row.median:+.4f}", (row.high if positive else row.low, i),
                    xytext=(8 if positive else -8, 0), textcoords="offset points",
                    ha="left" if positive else "right", va="center", color=colors[i], weight="semibold")
    ax.set_xlabel("Log-odds coefficient", color=INK, labelpad=9)
    fig.text(0.025, 0.035, "The lines show fold variation. The training sets overlap, so these ranges are descriptive.",
             color=MUTED, size=10)
    return fig


FIGURES = {"importance": importance_figure, "groups": groups_figure, "dependence": dependence_figure,
           "gain": gain_figure, "stability": stability_figure, "coefficients": lr_figure,
           "coefficient_magnitudes": lr_magnitude_figure}
