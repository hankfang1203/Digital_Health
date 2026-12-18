"""Aggregate tables and trial histories for the development-only tuning notebook."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from ..cv_folds import N_FOLDS
from ..exports import check
from ..release import read_csv, read_json
from .evaluation import SCORES, summarize
from .models import NAMES
from .tuning import best_trial
from .visualization import COLORS, GRAY


def audit_trials(run):
    """Reconstruct each objective from saved fold scores. No patient-level inputs."""
    record = read_json(run / "manifest.json")
    params = read_json(run / "best_params.json")
    trials = read_csv(run / "trials.csv")
    folds = read_csv(run / "trial_fold_metrics.csv")
    refits = read_csv(run / "fold_metrics.csv")
    summary = read_csv(run / "summary_metrics.csv").set_index("model")
    expected = {name: spec["trials"] for name, spec in record["config"]["models"].items()}
    check(trials.groupby("model").size().to_dict() == expected, "Incomplete study")
    check(len(trials) == record["trials"] and len(folds) == N_FOLDS * len(trials) == record["search_fits"],
          "Incorrect trial or fit count")
    metrics = folds.groupby(["model", "trial"])[SCORES].agg(["mean", "std"])
    metrics.columns = ["_".join(key) for key in metrics.columns]
    counts = folds.groupby(["model", "trial"]).fold.apply(lambda s: sorted(s.tolist()))
    check(all(seq == list(range(1, N_FOLDS + 1)) for seq in counts), "Missing or duplicated fold")
    pd.testing.assert_frame_equal(trials.set_index(["model", "trial"])[metrics.columns].sort_index(),
                                  metrics.sort_index(), check_exact=True)
    selected = folds.loc[folds.trial.eq(folds.model.map(record["best_trials"]))]
    keys = ["model", "fold"]
    pd.testing.assert_frame_equal(selected.set_index(keys)[SCORES].sort_index(),
                                  refits.set_index(keys)[SCORES].sort_index(), check_exact=True)
    pd.testing.assert_frame_equal(summarize(refits).sort_index(), summary.sort_index(), check_exact=True)
    for name, group in trials.groupby("model"):
        check(sorted(group.trial) == list(range(expected[name])), "Unexpected trial numbers")
        best = best_trial(group.to_dict("records"))
        check(best["trial"] == record["best_trials"][name] and json.loads(best["params"]) == params[name],
              f"{name} settings do not match its best trial")
        check(all(summary.at[name, k] == best[k] for k in metrics), f"{name} refit scores changed")
    return trials, summary.loc[list(NAMES)], params


def search_figure(trials, fixed, winners):
    """One point per full CV trial, with a common vertical scale across algorithms."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharey=True)
    for ax, (name, title) in zip(axes.flat, NAMES.items()):
        history = trials.loc[trials.model.eq(name)].sort_values("trial").set_index("trial")
        ap = history.average_precision_mean
        chosen = winners[name]
        color = COLORS[name]
        ax.axhline(fixed.at[name, "average_precision_mean"], ls="--", color=GRAY, lw=1.3)
        ax.scatter(ap.index, ap, color=color, s=27, alpha=0.65, linewidth=0)
        ax.step(ap.index, ap.cummax(), where="post", color=color, lw=1.8)
        ax.scatter(chosen, ap.at[chosen], color=color, s=85, edgecolor="white", lw=1.2, zorder=5)
        ax.set_title(title, weight="bold", loc="left", fontsize=12, pad=10, color="#172F47")
        ax.set_title(f"Trial {chosen}  ·  {ap.at[chosen]:.4f}", loc="right", fontsize=10,
                     color=color, pad=10)
        ax.set_xlim(-0.04 * len(ap), len(ap) - 1 + 0.04 * len(ap))
        ax.set_xticks(np.unique(np.linspace(0, len(ap) - 1, 6).round().astype(int)))
        ax.tick_params(colors="#475569", labelsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.grid(axis="y", color="#E2E8F0", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#CBD5E1")
    axes[0, 0].margins(y=0.13)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.19, top=0.93, hspace=0.42, wspace=0.10)
    fig.supylabel("Mean validation AP", x=0.012, y=0.56, fontsize=11)
    fig.supxlabel("Optuna trial number", y=0.112, fontsize=11)
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="", color=GRAY, label="Trial"),
        Line2D([], [], color=GRAY, label="Best so far"),
        Line2D([], [], color=GRAY, ls="--", label="Fixed settings")],
        loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.018))
    return fig
