"""Aggregate the frozen held-out predictions without fitting or adjusting the classifier."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq, root
from scipy.special import expit, logit

from ..exports import check
from ..release import TARGET
from .evaluation import decision_curve, fold_scores
from .visualization import save_curves


def calibration_diagnostics(y, p):
    """Estimate diagnostic coefficients only. Never transform the reported probabilities."""
    z = logit(np.clip(p, 1e-6, 1 - 1e-6))
    citl = brentq(lambda a: expit(a + z).sum() - y.sum(), -60, 60)

    def equations(coefficients):
        error = expit(coefficients[0] + coefficients[1] * z) - y
        return error.sum(), (error * z).sum()

    # Complete or quasi-complete separation gives no finite logistic slope.
    neg, pos = z[y == 0], z[y == 1]
    a, b = np.nan, np.nan
    if neg.min() < pos.max() and pos.min() < neg.max():
        fit = root(equations, [citl, 1.0])
        if fit.success and np.max(np.abs(fit.fun)) < 1e-6:
            a, b = fit.x
    return {"calibration_in_the_large": citl, "calibration_intercept": a, "calibration_slope": b}


def performance(y, p, threshold):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    flag = p >= threshold
    tn, fp, fn, tp = np.bincount(2 * y + flag, minlength=4)
    sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
    return {
        "prevalence": y.mean(), "mean_predicted_risk": p.mean(), **fold_scores(y, p),
        **calibration_diagnostics(y, p),
        "sensitivity": sensitivity, "specificity": specificity,
        "ppv": tp / (tp + fp) if tp + fp else np.nan,
        "npv": tn / (tn + fn) if tn + fn else np.nan,
        "accuracy": (tp + tn) / len(y), "balanced_accuracy": (sensitivity + specificity) / 2,
        "f1": 2 * tp / (2 * tp + fp + fn), "flagged_fraction": flag.mean(),
    }


def interval_table(y, p, threshold, *, iterations, seed, method):
    """Resample paired outcomes and predictions. Record the number of defined draws."""
    check(method == "patient percentile 95%" and iterations > 0, "Invalid interval settings")
    y, p = np.asarray(y), np.asarray(p)
    check(set(y) == {0, 1} and y.shape == p.shape, "Need paired predictions and both classes")
    check(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid probabilities")
    estimates = pd.Series(performance(y, p, threshold), name="estimate")
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(iterations):
        ix = rng.integers(len(y), size=len(y))
        if y[ix].min() != y[ix].max():
            draws.append(performance(y[ix], p[ix], threshold))
    samples = pd.DataFrame(draws, columns=estimates.index, dtype=float)
    return pd.DataFrame({"estimate": estimates, "lower_95": samples.quantile(0.025),
                         "upper_95": samples.quantile(0.975), "valid_draws": samples.count()}
                        ).rename_axis("metric")


def save_report(predictions, threshold, bootstrap, out):
    check(predictions.subject_id.is_unique, "Duplicate patient in bootstrap input")
    y, p = predictions[TARGET].to_numpy(), predictions.probability.to_numpy()
    flag = (p >= threshold).astype(int)
    check(np.array_equal(predictions.predicted_positive, flag), "Frozen decision mismatch")
    table = interval_table(y, p, threshold, **bootstrap)
    table.to_csv(out / "test_metrics.csv")
    matrix = np.bincount(2 * y + flag, minlength=4).reshape(2, 2)
    pd.DataFrame(matrix, index=["no_aki", "aki"], columns=["predicted_no_aki", "predicted_aki"]
                 ).rename_axis("observed").to_csv(out / "confusion_matrix.csv")
    # Quantile boundaries match sklearn calibration_curve, including ties at a boundary.
    edges = np.percentile(p, np.linspace(0, 100, 11))
    groups = np.searchsorted(edges[1:-1], p) + 1
    bins = pd.DataFrame({"decile": groups, "risk": p, "event": y}).groupby("decile")
    bins.agg(patients=("event", "size"), events=("event", "sum"),
             mean_risk=("risk", "mean"), observed_rate=("event", "mean")).to_csv(out / "calibration.csv")
    scores = pd.DataFrame({TARGET: y, "xgboost": p})
    dca = decision_curve(scores, ["xgboost"])
    dca.to_csv(out / "decision_curve.csv", index=False)
    save_curves(scores, dca, out / "figures", models=["xgboost"], threshold=threshold)
