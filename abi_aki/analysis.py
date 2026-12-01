"""Discrimination, uncertainty, calibration, net benefit and model explanations."""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             roc_auc_score, roc_curve, precision_recall_curve)

from .data_audit import write_json
from .modeling import BalancedXGBoost, training_data


def save_figure(figure, path, synthetic=False):
    if synthetic:
        figure.suptitle("SYNTHETIC DATA — software validation only", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.94) if synthetic else (0, 0, 1, 1))
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def _logistic_fit(y, x, offset):
    """Newton-Raphson logistic regression; returns coefficients for columns of x (with offset)."""
    beta = np.zeros(x.shape[1])
    for _ in range(100):
        eta = np.clip(x @ beta + offset, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        hessian = x.T @ (x * (mu * (1 - mu))[:, None]) + 1e-9 * np.eye(x.shape[1])
        step = np.linalg.solve(hessian, x.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def calibration_stats(y, probability):
    """Calibration slope (y ~ a + b*logit(p)) and calibration-in-the-large (y ~ a + offset(logit(p)))."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    if len(np.unique(y)) < 2:
        return {"calibration_slope": None, "calibration_in_the_large": None}
    slope = _logistic_fit(y, np.column_stack([np.ones_like(lp), lp]), np.zeros_like(lp))[1]
    citl = _logistic_fit(y, np.ones((len(y), 1)), lp)[0]
    return {"calibration_slope": float(slope), "calibration_in_the_large": float(citl)}


def metrics(y, probability, threshold):
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    pred = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    divide = lambda a, b: float(a / b) if b else None
    both = len(np.unique(y)) == 2
    return {"n": len(y), "positive_n": int(y.sum()), "prevalence": float(y.mean()),
            "auroc": float(roc_auc_score(y, probability)) if both else None,
            "average_precision": float(average_precision_score(y, probability)) if both else None,
            "brier": float(brier_score_loss(y, probability)), "accuracy": float((y == pred).mean()),
            "sensitivity": divide(tp, tp + fn), "specificity": divide(tn, tn + fp),
            "ppv": divide(tp, tp + fp), "npv": divide(tn, tn + fn), "f1": divide(2 * tp, 2 * tp + fp + fn),
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn), **calibration_stats(y, probability)}


def bootstrap_ci(y, p, iterations, seed):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    values = []
    for _ in range(iterations):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            values.append([roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i]), brier_score_loss(y[i], p[i])])
    if not values:
        return {"valid_resamples": 0}
    bounds = np.quantile(values, [0.025, 0.975], axis=0)
    return {"valid_resamples": len(values), **{name: bounds[:, i].tolist() for i, name in enumerate(["auroc", "average_precision", "brier"])}}


def paired_compare(predictions, first, second, iterations, seed):
    """Paired patient bootstrap of test AUROC/AP: experiment `second` minus experiment `first`."""
    a = predictions.loc[predictions.experiment.eq(first) & predictions.split.eq("test")]
    b = predictions.loc[predictions.experiment.eq(second) & predictions.split.eq("test")]
    joined = a.merge(b, on=["subject_id", "stay_id", "aki_label"], suffixes=("_a", "_b"), validate="one_to_one")
    y, pa, pb = joined.aki_label.to_numpy(), joined.probability_a.to_numpy(), joined.probability_b.to_numpy()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(iterations):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            diffs.append([roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]),
                          average_precision_score(y[i], pb[i]) - average_precision_score(y[i], pa[i])])
    result = {"comparison": f"{second} minus {first}", "n": len(y),
              "delta_auroc": float(roc_auc_score(y, pb) - roc_auc_score(y, pa)),
              "delta_average_precision": float(average_precision_score(y, pb) - average_precision_score(y, pa))}
    if diffs:
        result["ci95_delta_auroc"] = np.quantile(np.asarray(diffs)[:, 0], [0.025, 0.975]).tolist()
        result["ci95_delta_average_precision"] = np.quantile(np.asarray(diffs)[:, 1], [0.025, 0.975]).tolist()
    return result


def plot_curves(test_predictions, path, synthetic, title_suffix=""):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for name, part in test_predictions.groupby("experiment"):
        fpr, tpr, _ = roc_curve(part.aki_label, part.probability)
        precision, recall, _ = precision_recall_curve(part.aki_label, part.probability)
        observed, predicted = calibration_curve(part.aki_label, part.probability, n_bins=8, strategy="quantile")
        axes[0].plot(fpr, tpr, label=name)
        axes[1].plot(recall, precision, label=name)
        axes[2].plot(predicted, observed, marker="o", label=name)
    axes[0].plot([0, 1], [0, 1], "k--")
    axes[2].plot([0, 1], [0, 1], "k--")
    for ax, title, xlabel, ylabel in zip(axes, ["Test ROC", "Test precision-recall", "Test calibration"],
                                        ["False positive rate", "Recall", "Mean predicted risk"],
                                        ["True positive rate", "Precision", "Observed AKI fraction"]):
        ax.set(title=title + title_suffix, xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=7)
    save_figure(fig, path, synthetic)


def paired_ablation(predictions, iterations, seed):
    """Paired patient bootstrap for adding first-day dynamic features."""
    results = []
    for name in ["lr", "rf", "xgboost", "mlp"]:
        base = predictions.loc[predictions.experiment.eq("baseline__" + name) & predictions.split.eq("test")]
        advanced = predictions.loc[predictions.experiment.eq("advanced__" + name) & predictions.split.eq("test")]
        joined = base.merge(advanced, on=["subject_id", "stay_id", "aki_label"], suffixes=("_baseline", "_advanced"), validate="one_to_one")
        if joined.empty:
            continue
        rng = np.random.default_rng(seed)
        y = joined.aki_label.to_numpy()
        a, b = joined.probability_baseline.to_numpy(), joined.probability_advanced.to_numpy()
        diffs = []
        for _ in range(iterations):
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) == 2:
                diffs.append([roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]), average_precision_score(y[i], b[i]) - average_precision_score(y[i], a[i])])
        result = {"model": name, "n": len(y), "direction": "advanced_minus_static_baseline",
                  "delta_auroc": float(roc_auc_score(y, b) - roc_auc_score(y, a)),
                  "delta_average_precision": float(average_precision_score(y, b) - average_precision_score(y, a)),
                  "valid_resamples": len(diffs)}
        if diffs:
            result["ci95_delta_auroc"] = np.quantile(np.asarray(diffs)[:, 0], [0.025, 0.975]).tolist()
            result["ci95_delta_average_precision"] = np.quantile(np.asarray(diffs)[:, 1], [0.025, 0.975]).tolist()
        results.append(result)
    return results


def model_shap_values(model, transformed, background, names):
    """Use native XGBoost TreeSHAP to avoid SHAP/XGBoost model-parser drift."""
    import shap
    if isinstance(model, BalancedXGBoost):
        from xgboost import DMatrix
        contributions = model.model_.get_booster().predict(DMatrix(transformed), pred_contribs=True)
        return shap.Explanation(values=contributions[:, :-1], base_values=contributions[:, -1],
                                data=transformed, feature_names=list(names))
    if hasattr(model, "coef_"):
        explainer = shap.LinearExplainer(model, background, feature_names=names)
    else:
        explainer = shap.TreeExplainer(model, data=background, feature_names=names)
    explanation = explainer(transformed)
    return explanation[:, :, 1] if explanation.values.ndim == 3 else explanation


def explain(bundle, frame, output, seed):
    train = frame.loc[frame.split.eq("train"), bundle["features"]]
    test = frame.loc[frame.split.eq("test"), bundle["features"]]
    target = frame.loc[frame.split.eq("test"), "aki_label"]
    pipeline = bundle["pipeline"]
    importance = permutation_importance(pipeline, test, target, scoring="average_precision", n_repeats=5, random_state=seed, n_jobs=1)
    pd.DataFrame({"feature": bundle["features"], "importance": importance.importances_mean,
                  "std": importance.importances_std}).sort_values("importance", ascending=False).to_csv(output / "permutation_importance.csv", index=False)
    try:
        import shap
    except ImportError:
        return {"shap": "skipped_missing_optional_dependency", "permutation": "completed"}
    prep = pipeline.named_steps["preprocess"]
    names = prep.get_feature_names_out()
    background = prep.transform(train.sample(min(len(train), 100), random_state=seed))
    sample = test.head(100)
    transformed = prep.transform(sample)
    model = pipeline.named_steps["model"]
    explanation = model_shap_values(model, transformed, background, names)
    pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(explanation.values).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False).to_csv(output / "shap_importance.csv", index=False)
    shap.plots.beeswarm(explanation, max_display=20, show=False)
    save_figure(plt.gcf(), output / "shap_summary.png", bundle["config"].get("synthetic", False))
    shap.plots.waterfall(explanation[0], max_display=15, show=False)
    save_figure(plt.gcf(), output / "shap_individual.png", bundle["config"].get("synthetic", False))
    write_json(output / "shap_example.json", {"stay_id": int(frame.loc[sample.index[0], "stay_id"]),
               "note": "Explains transformed model inputs; LR and XGBoost usually use log-odds, RF uses probability. Not causal effects."})
    return {"shap": "completed", "permutation": "completed", "shap_n": len(sample)}


def analyze(prepared, run, output, iterations=None):
    run, output = Path(run), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run / "experiment.json").read_text())
    config = meta["config"]
    iterations = iterations if iterations is not None else config["bootstrap_iterations"]
    predictions = pd.read_csv(run / "predictions.csv")
    results, cis = [], {}
    for (name, split), part in predictions.groupby(["experiment", "split"]):
        result = metrics(part.aki_label, part.probability, float(part.threshold.iloc[0]))
        results.append({"experiment": name, "split": split, **result})
        if split == "test":
            cis[name] = bootstrap_ci(part.aki_label, part.probability, iterations, config["seed"])
    pd.DataFrame(results).to_csv(output / "metrics.csv", index=False)
    write_json(output / "test_confidence_intervals.json", cis)
    write_json(output / "paired_feature_ablation.json", paired_ablation(predictions, iterations, config["seed"]))
    exploratory = set(meta.get("exploratory_models", config.get("exploratory_models", [])))
    is_exploratory = predictions.experiment.str.split("__").str[1].isin(exploratory)
    test = predictions.loc[predictions.split.eq("test")]
    plot_curves(test.loc[~is_exploratory.loc[test.index]], output / "roc_pr_calibration.png", config.get("synthetic", False))
    nn_summary = None
    if is_exploratory.any():
        # Exploratory neural network: reported on its own, next to the selected model for reference.
        nn_names = sorted(predictions.loc[is_exploratory, "experiment"].unique())
        nn_test = test.loc[test.experiment.isin(nn_names + [meta["selected_experiment"]])]
        plot_curves(nn_test, output / "nn_roc_pr_calibration.png", config.get("synthetic", False), " (NN vs selected)")
        nn_table = pd.DataFrame(results)
        nn_table.loc[nn_table.experiment.isin(nn_names)].to_csv(output / "nn_metrics.csv", index=False)
        nn_summary = {"experiments": nn_names,
                      "test_confidence_intervals": {name: cis.get(name) for name in nn_names},
                      "versus_selected": [paired_compare(predictions, meta["selected_experiment"], name, iterations, config["seed"])
                                          for name in nn_names if name != meta["selected_experiment"]],
                      "architecture": "MLP, 3 hidden layers (ReLU, Adam, early stopping), class-balanced sample weights; grid over widths and L2",
                      "best_params": {e["experiment"]: e["best_params"] for e in meta["experiments"] if e["experiment"] in nn_names}}
        write_json(output / "nn_comparison.json", nn_summary)
    selected = predictions.loc[predictions.experiment.eq(meta["selected_experiment"]) & predictions.split.eq("test")]
    thresholds = np.linspace(0.01, 0.8, 80)
    rows = []
    y, p = selected.aki_label.to_numpy(), selected.probability.to_numpy()
    for t in thresholds:
        positive = p >= t
        net = ((positive & (y == 1)).sum() - (positive & (y == 0)).sum() * t / (1 - t)) / len(y)
        rows.append({"threshold": t, "model": net, "treat_all": y.mean() - (1 - y.mean()) * t / (1 - t), "treat_none": 0})
    dca = pd.DataFrame(rows)
    dca.to_csv(output / "decision_curve.csv", index=False)
    ax = dca.plot(x="threshold", y=["model", "treat_all", "treat_none"], title="Exploratory decision curve (test)")
    ax.set_ylabel("Net benefit")
    save_figure(ax.figure, output / "decision_curve.png", config.get("synthetic", False))
    frame = training_data(prepared).merge(pd.read_csv(run / "split.csv")[["subject_id", "stay_id", "split"]], on=["subject_id", "stay_id"], validate="one_to_one")
    bundle = joblib.load(run / "selected_model.joblib")
    numeric = frame[bundle["features"]].select_dtypes(include="number").columns
    description = []
    for label, part in frame.groupby("aki_label"):
        for col in numeric:
            values = part[col].dropna()
            description.append({"aki_label": int(label), "feature": col, "n": len(values), "missing_n": int(part[col].isna().sum()),
                                "median": values.median(), "q25": values.quantile(0.25), "q75": values.quantile(0.75)})
    pd.DataFrame(description).to_csv(output / "group_descriptive.csv", index=False)
    cohort = pd.read_csv(Path(prepared) / "cohort.csv")
    subgroup = selected.merge(cohort, on=["subject_id", "stay_id"], validate="one_to_one")
    subgroup_rows = []
    for col in ["gender", "abi_tbi", "abi_subarachnoid", "abi_intracerebral", "abi_ischemic_stroke", "history_ckd"]:
        for value, part in subgroup.groupby(col):
            subgroup_rows.append({"variable": col, "value": str(value), **metrics(part.aki_label, part.probability, float(part.threshold.iloc[0]))})
    pd.DataFrame(subgroup_rows).to_csv(output / "subgroups.csv", index=False)
    explanation = explain(bundle, frame, output, config["seed"])
    report = {"status": "completed", "positive_class": "1 = new AKI in (24h,168h] during the index ICU stay",
              "score_source": "predict_proba[:,1]", "auprc_definition": "average precision (not trapezoidal PR area)",
              "selection": meta["selected_experiment"], "threshold_source": "validation only, Youden J",
              "bootstrap": {"unit": "patient", "iterations": iterations, "ci": "percentile 95%"},
              "explanations": explanation, "sofa": "not_computed: no validated 0-24h SOFA input",
              "limitations": ["Internal MIMIC validation only", "No prospective deployment validation", "Class-weighted probabilities are not post-hoc recalibrated", "DCA is exploratory", "Subgroup results are descriptive; small groups unstable"]}
    write_json(output / "analysis_status.json", report)
    table = pd.DataFrame(results)
    columns = ["experiment", "n", "prevalence", "auroc", "average_precision", "brier", "calibration_slope", "calibration_in_the_large"]
    tested = table.loc[table.split.eq("test")]
    nn_rows = tested.experiment.str.split("__").str[1].isin(exploratory)
    test_summary = tested.loc[~nn_rows, columns]
    text = "# Experiment report\n\n" + f"Selected on validation: `{meta['selected_experiment']}`. Positive class: new AKI in (24h, 168h] during the index ICU stay.\n\n"
    text += "AUPRC is average precision. Thresholds were selected on validation; test was not used for model selection.\n\n```text\n" + test_summary.to_string(index=False) + "\n```\n\n"
    text += "See paired_feature_ablation.json for paired patient-bootstrap differences between static Baseline and static+dynamic Advanced.\n\n"
    if nn_summary:
        text += "## Exploratory neural network (not eligible for model selection)\n\n```text\n" + tested.loc[nn_rows, columns].to_string(index=False) + "\n```\n\n"
        for comparison in nn_summary["versus_selected"]:
            ci = comparison.get("ci95_delta_auroc", [float("nan")] * 2)
            text += f"- {comparison['comparison']}: ΔAUROC {comparison['delta_auroc']:.3f} (95% CI {ci[0]:.3f} to {ci[1]:.3f})\n"
        text += "\nSee nn_metrics.csv, nn_comparison.json and nn_roc_pr_calibration.png.\n\n"
    text += "Class-weighted scores require further calibration and external validation before clinical use. SHAP describes association, not causation.\n"
    if config.get("synthetic"):
        text = "**SYNTHETIC DEMO: these numbers are software checks, not clinical results.**\n\n" + text
    (output / "REPORT.md").write_text(text)
    return report
