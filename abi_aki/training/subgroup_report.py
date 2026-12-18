"""Aggregate-only tables and charts for the ten prespecified subgroups."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

INK, MUTED, BLUE, TEAL, RUST = "#142E46", "#52677B", "#2864AF", "#087F80", "#B6501D"
TITLES = {"average_precision": "Average precision ↑", "auroc": "AUROC ↑", "brier": "Brier score ↓",
          "prevalence": "AKI prevalence", "sensitivity": "Sensitivity", "specificity": "Specificity"}


def interval_table(intervals, metrics):
    """Keep non-estimable measures distinct from a true zero."""
    frame = intervals.set_index(["subgroup", "metric"])
    result = {}
    for metric in metrics:
        values = frame.xs(metric, level="metric")
        fmt = ".1%" if metric == "prevalence" else ".4f"
        result[TITLES[metric]] = values.apply(
            lambda r: (f"{r.estimate:{fmt}} ({r.lower_95:{fmt}}–{r.upper_95:{fmt}})"
                       if r.valid_draws else "Not estimable"), axis=1)
    return pd.DataFrame(result).rename_axis("Subgroup")


def layout(table, panels, title, subtitle, height=6.7):
    fig, axes = plt.subplots(1, panels, figsize=(13, height), squeeze=False)
    fig.subplots_adjust(left=0.294, right=0.966, bottom=0.131, top=0.79, wspace=0.20)
    fig.text(0.022, 0.922, title, size=17, weight="bold", color=INK)
    fig.text(0.022, 0.867, subtitle, size=10.5, color=MUTED)
    fig.text(0.022, 0.815, "Subgroup", size=11, weight="bold", color=INK)
    fig.text(0.27, 0.815, "AKI / n", size=11, weight="bold", color=INK, ha="right")
    ckd = table.loc[table.subgroup.eq("Documented CKD")].iloc[0]
    fig.text(0.022, 0.026, f"ABI subtypes can overlap. Of {ckd.patients} patients with documented CKD, "
             f"only {ckd.patients - ckd.cases} had no AKI. Interpret these estimates cautiously.",
             size=10, color=MUTED)
    axes = axes[0]
    pos = axes[0].get_position()
    y = np.arange(len(table))
    for ax in axes:
        ax.set(ylim=(len(y) - 0.5, -0.5), yticks=[])
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E3EBF1", lw=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", length=0, pad=7, colors=MUTED, labelsize=9)
    for i, row in enumerate(table.itertuples()):
        top = pos.y1 - i * pos.height / len(y)
        center = top - 0.5 * pos.height / len(y)
        if i and table.dimension.iloc[i-1] != row.dimension:
            fig.add_artist(plt.Line2D([0.022, 0.966], [top, top], transform=fig.transFigure,
                                      color="#CBD9E3", linewidth=0.8))
        fig.text(0.022, center, row.subgroup, va="center", size=10.5, color=INK)
        fig.text(0.27, center, f"{row.cases} / {row.patients}", va="center", ha="right",
                 size=10.5, color=MUTED)
    return fig, axes, y


def bars(ax, y, values, color, fmt=".4f", height=0.6):
    left, right = ax.get_xlim()
    ax.barh(y, values, color=color, height=height)
    for center, value in zip(y, values):
        inside = (value - left) > (right - left) * 0.35
        ax.annotate(format(value, fmt) if np.isfinite(value) else "N/A",
                    (value if np.isfinite(value) else left, center),
                    xytext=(-6 if inside else 6, 0), textcoords="offset points",
                    ha="right" if inside else "left", va="center", weight="semibold",
                    color="white" if inside else INK, size=10)


def composition_figure(table):
    fig, (size, rate), y = layout(table, 2, "Patients and AKI prevalence",
                                  "Each row counts patients with AKI and all patients in the subgroup.")
    for ax, title in [(size, "Patients"), (rate, "AKI prevalence")]:
        ax.set_title(title, weight="bold", size=11, color=INK, pad=12)
    size.set_xlim(0, max(1, table.patients.max() * 1.05))
    size.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    rate.set_xlim(0, 1)
    rate.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    bars(size, y, table.patients, BLUE, "d")
    bars(rate, y, table.prevalence, TEAL, ".1%")
    return fig


def score_figure(table):
    fig, axes, y = layout(table, 3, "XGBoost performance by subgroup",
                          "Each axis starts above zero. Interpret average precision alongside AKI prevalence.")
    for ax, metric, color in zip(axes, ["average_precision", "auroc", "brier"], [BLUE, TEAL, RUST]):
        values = table[metric]
        pad = max(0.005, 0.1 * (values.max() - values.min()))
        ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(
            max(0, values.min() - pad), min(1, values.max() + pad))
        ax.set_xticks(ticks)
        ax.set_xlim(max(0, ticks[0]), min(1, ticks[-1]))
        ax.set_title(TITLES[metric], weight="bold", size=11, color=INK, pad=12)
        bars(ax, y, values, color)
    return fig


def classification_figure(table):
    fig, (ax,), y = layout(table, 1, "Sensitivity and specificity at the frozen cutoff",
                           "Sensitivity is the fraction of AKI cases flagged. Specificity is the fraction of non-cases below the cutoff.",
                           height=8)
    ax.set_xlim(0, 1)
    bars(ax, y - 0.2, table.sensitivity, BLUE, height=0.36)
    bars(ax, y + 0.2, table.specificity, TEAL, height=0.36)
    ax.legend(handles=[Patch(color=BLUE, label="Sensitivity"), Patch(color=TEAL, label="Specificity")],
              frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, labelcolor=INK)
    return fig
