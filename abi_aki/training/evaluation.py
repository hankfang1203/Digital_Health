"""Fold metrics for selection and pooled out-of-fold diagnostics."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from ..analysis import metrics
from ..exports import check
from ..modeling import choose_threshold
from ..release import TARGET

SCORES = ["average_precision", "auroc", "brier"]


def fold_scores(y, p):
    return {"average_precision": average_precision_score(y, p),
            "auroc": roc_auc_score(y, p), "brier": brier_score_loss(y, p)}


def validate_oof(oof, expected, names):
    keys = ["subject_id", "fold", TARGET]
    check(oof.subject_id.is_unique and oof[keys].equals(expected[keys]),
          "OOF patients, folds or labels do not match the development rows")
    p = oof[list(names)].to_numpy()
    check(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid or missing OOF probabilities")


def summarize(fold_metrics):
    table = fold_metrics.groupby("model")[SCORES].agg(["mean", "std"])
    table.columns = ["_".join(key) for key in table.columns]
    return table.sort_values(["average_precision_mean", "brier_mean"], ascending=[False, True])


def pooled_diagnostics(oof, names):
    # Only the primary model's threshold is frozen by selection in notebook 02.
    y = oof[TARGET].to_numpy()
    rows = []
    for name in names:
        p = oof[name].to_numpy()
        threshold = choose_threshold(y, p)
        scores = metrics(y, p, threshold)
        rows.append({"model": name, "exploratory_threshold": threshold, **scores,
                     "balanced_accuracy": (scores["sensitivity"] + scores["specificity"]) / 2})
    return pd.DataFrame(rows).set_index("model")


def decision_curve(oof, names):
    y = oof[TARGET].to_numpy()
    t = np.arange(1, 81) / 100
    odds = t / (1 - t)
    table = {"threshold": t, "monitor_all": y.mean() - (1 - y.mean()) * odds,
             "monitor_none": np.zeros_like(t)}
    for name in names:
        flag = oof[name].to_numpy()[:, None] >= t
        table[name] = ((flag & (y[:, None] == 1)).mean(axis=0)
                       - (flag & (y[:, None] == 0)).mean(axis=0) * odds)
    return pd.DataFrame(table)
