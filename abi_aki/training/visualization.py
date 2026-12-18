"""Aggregate prediction curves. Never display individual predictions."""

import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from ..release import TARGET
from .models import NAMES

COLORS = {"lr": "#3561AD", "rf": "#00856D", "xgboost": "#D46722", "catboost": "#803F96"}
GRAY = "#64748B"


def _axes(title, xlabel, ylabel, limits=(0, 1), ylim=(0, 1.02)):
    fig, ax = plt.subplots(figsize=(6.3, 5.0), layout="constrained")
    ax.set_title(title, loc="left", weight="bold", pad=14, size=15, color="#172F47")
    ax.set(xlabel=xlabel, ylabel=ylabel, xlim=limits, ylim=ylim)
    ax.tick_params(colors="#394D63", length=0, pad=7)
    ax.grid(color="#E3EAF0", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    return fig, ax


def save_curves(oof, dca, folder, *, models=None, threshold=None):
    folder.mkdir(parents=True, exist_ok=True)
    y = oof[TARGET]
    panels = {
        "roc": _axes("ROC curve", "False positive rate", "Sensitivity"),
        "pr": _axes("Precision–recall curve", "Recall", "Precision"),
        "calibration": _axes("Calibration by risk decile", "Mean predicted AKI risk", "Observed AKI rate"),
        "decision": _axes("Decision curve", "Risk threshold", "Net benefit",
                          (0, dca.threshold.max()), (-0.1, max(0.72, y.mean() + 0.05))),
    }
    for name in (NAMES if models is None else models):
        label = NAMES[name]
        p = oof[name]
        style = {"color": COLORS[name], "label": label, "lw": 1.8}
        fpr, tpr, _ = roc_curve(y, p)
        panels["roc"][1].plot(fpr, tpr, **style)
        precision, recall, _ = precision_recall_curve(y, p)
        panels["pr"][1].step(recall, precision, where="post", **style)
        observed, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
        panels["calibration"][1].plot(predicted, observed, marker="o", markersize=4, **style)
        panels["decision"][1].plot(dca.threshold, dca[name], **style)
    if threshold is not None:
        flag = oof["xgboost"] >= threshold
        sensitivity = flag[y == 1].mean()
        point = {"color": "#172F47", "s": 44, "edgecolor": "white", "zorder": 4,
                 "label": f"Cutoff {threshold:.3f}"}
        panels["roc"][1].scatter(flag[y == 0].mean(), sensitivity, **point)
        if flag.any():
            panels["pr"][1].scatter(sensitivity, y[flag].mean(), **point)
        panels["decision"][1].axvline(threshold, color="#172F47", ls=":", lw=1.1,
                                      label=f"Cutoff {threshold:.3f}")
    ref = {"color": GRAY, "ls": "--", "lw": 1.2}
    panels["roc"][1].plot([0, 1], [0, 1], label="Chance", **ref)
    panels["pr"][1].axhline(y.mean(), label=f"Prevalence {y.mean():.1%}", **ref)
    panels["calibration"][1].plot([0, 1], [0, 1], label="Ideal", **ref)
    panels["decision"][1].plot(dca.threshold, dca.monitor_all, label="Monitor all", **ref)
    panels["decision"][1].axhline(0, color=GRAY, ls=":", label="Monitor none")
    for name, (fig, ax) in panels.items():
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  ncol=2 if name == "decision" and threshold is not None else 3,
                  fontsize=9, frameon=False, columnspacing=1.3)
        fig.savefig(folder / f"{name}.png", dpi=160, facecolor="white")
        plt.close(fig)
