"""Verify the saved development predictions and display aggregate performance."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

from ..exports import check
from ..release import TARGET, read_csv
from .evaluation import SCORES, fold_scores, validate_oof
from .feature_ablation import LABELS, paired_results


def audit_ablation(run):
    """Check fold pairing, metric values, signs and SDs without returning patient rows."""
    folds = read_csv(run / "fold_metrics.csv")
    reference = read_csv(run / "A/oof_predictions.csv")
    for key in LABELS:
        oof = read_csv(run / key / "oof_predictions.csv")
        validate_oof(oof, reference, ["probability"])
        rows = folds.loc[folds.variant.eq(key)].set_index("fold")
        for number, part in oof.groupby("fold"):
            row = rows.loc[number]
            check(row.validation_n == len(part) and row.positive_n == part[TARGET].sum(),
                  "Inconsistent validation counts")
            for metric, value in fold_scores(part[TARGET], part.probability).items():
                check(row[metric] == value, f"{key} fold {number} {metric} disagrees with OOF file")
    summary, paired, changes = paired_results(folds)
    for table, name in [(summary, "summary_metrics"), (paired, "paired_fold_deltas"),
                        (changes, "paired_summary")]:
        pd.testing.assert_frame_equal(table.reset_index(), read_csv(run / f"{name}.csv"), check_exact=True)
    return folds, summary, paired, changes


def performance_figure(summary):
    """Plot the actual five-fold mean of each metric for all six feature sets."""
    labels = {**LABELS, "E": "No creatinine or urine output", "F": "No treatment features"}
    means = summary.loc[list(labels), [f"{metric}_mean" for metric in SCORES]]
    titles = ["Average precision ↑", "AUROC ↑", "Brier score ↓"]
    colors = ["#2864AF", "#087F80", "#B6501D"]
    ink, muted = "#152D45", "#52677B"
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.25))
    fig.subplots_adjust(left=0.255, right=0.967, bottom=0.105, top=0.735, wspace=0.18)
    fig.text(0.025, 0.901, "XGBoost performance by feature set", color=ink, fontsize=18, weight="bold")
    fig.text(0.025, 0.833, "Five-fold means   ·   Each axis starts above zero and uses a different scale.",
             color=muted, fontsize=11)
    fig.text(0.025, 0.768, "Feature set", color=ink, weight="bold", fontsize=12)
    for ax, metric, title, color in zip(axes, SCORES, titles, colors, strict=True):
        values = means[f"{metric}_mean"]
        # Keep the true score at each bar tip and crop the axis around all six means.
        low, high = values.min(), values.max()
        pad = max((high - low) * 0.1, 0.001)
        ticks = MaxNLocator(nbins=5, steps=[1, 1.5, 2, 2.5, 3, 5, 10]).tick_values(low - pad, high + pad)
        left, right = max(0, ticks[0]), min(1, ticks[-1])
        ax.set_xticks(ticks[(ticks >= left) & (ticks <= right)])
        ax.set(xlim=(left, right), ylim=(len(values) - 0.5, -0.5), yticks=[])
        ax.text(0.5, 1.052, title, transform=ax.transAxes, ha="center",
                fontsize=12, color=ink, weight="bold")
        bars = ax.barh(range(len(values)), values, height=0.61, color=color)
        ax.tick_params(axis="x", labelsize=9, colors=muted, length=0, pad=7)
        ax.grid(axis="x", color="#E3EBF1", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        for bar, value in zip(bars, values):
            inside = (value - left) >= 0.35 * (right - left)
            ax.annotate(f"{value:.4f}", (value, bar.get_y() + bar.get_height() / 2),
                        xytext=(-6 if inside else 6, 0), textcoords="offset points",
                        ha="right" if inside else "left", va="center", fontsize=10.5,
                        color="white" if inside else ink, weight="semibold")
    pos = axes[0].get_position()
    for i, (key, label) in enumerate(labels.items()):
        y = pos.y1 - (i + 0.5) * pos.height / len(labels)
        fig.text(0.025, y, key, va="center", color=muted, fontsize=11, weight="bold")
        fig.text(0.052, y, label, va="center", color=ink, fontsize=10.5,
                 weight="bold" if key == "A" else "normal")
    return fig
