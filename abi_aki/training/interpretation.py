"""Step 06. Explain frozen models on development predictors and save only aggregates."""

import argparse
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit

from ..cv_folds import N_FOLDS
from ..data_audit import write_json
from ..exports import check, digest
from ..release import TARGET, feature_metadata, file_checksums, read_csv, read_json
from .evaluation import validate_oof
from .feature_ablation import saved_development
from .fixed_settings import source_record

CONFIG = "configs/training/interpretation.json"
PROTOCOL = "configs/training/final_evaluation.json"
STAGE = "06_interpretation"
BINARY = {"history_ckd", "history_hypertension", "history_hyperlipidemia", "history_diabetes",
          "has_prior_admission", "vasopressor_use", "ventilation_documented", "mannitol_use",
          "hypertonic_saline_use"}


def verified(path, checksum):
    check(digest(path) == checksum, f"Checksum mismatch for {path.name}")
    return path


def sources(root):
    """Pin all sources by manifest. Never traverse the evaluation directory."""
    cfg = read_json(root / CONFIG)
    plan = read_json(root / PROTOCOL)
    runs = root / "experiments"
    check(cfg["source_run"] == "03_final_evaluation/run_001"
          and plan["selection_run"] == "02_tuning_and_selection/run_002"
          and cfg["ablation_run"] == "04_feature_ablation/run_001", "Unexpected source run")
    final = runs / cfg["source_run"]
    saved = read_json(verified(final / "manifest.json", cfg["source_manifest_sha256"]))
    selection = runs / plan["selection_run"]
    record = read_json(verified(selection / "manifest.json", plan["selection_manifest_sha256"]))
    choice = read_json(verified(selection / "selection.json", plan["selection_sha256"]))
    check(saved["selection"] == choice and saved["config"] == plan and not plan["recalibrate"]
          and saved["test_prediction_passes"] == saved["fits"] == 1
          and (choice["primary_model"], choice["setting"], choice["trial"], choice["feature_set"])
          == ("xgboost", "tuned", 35, "advanced") and choice["source_run"] == "02_tuning/run_001",
          "Frozen decision differs from Step 03")
    tuning = runs / choice["source_run"]
    tuned = read_json(verified(tuning / "manifest.json", record["tuning_manifest_sha256"]))
    ablation = runs / cfg["ablation_run"]
    ref = read_json(verified(ablation / "manifest.json", cfg["ablation_manifest_sha256"]))
    check(saved["data"] == choice["data"] == tuned["data"] == ref["data"]
          and saved["data"]["n_development"] == 2201
          and tuned["best_trials"]["lr"] == cfg["lr_trial"] == 4
          and tuned["best_trials"]["xgboost"] == choice["trial"]
          and ref["ablation"] == plan["secondary_analyses"]["ablation"]
          and ref["exact_reference_match"], "Inconsistent source data or trial")
    provenance = {"settings": cfg, "protocol_sha256": digest(root / PROTOCOL),
                  "selection_sha256": plan["selection_sha256"], "data": saved["data"],
                  "tuning_manifest_sha256": record["tuning_manifest_sha256"],
                  "trial": choice["trial"], "threshold": choice["threshold"],
                  "model_sha256": saved["file_checksums"]["model.joblib"],
                  "metadata_sha256": saved["file_checksums"]["feature_metadata.json"]}
    return provenance, choice, tuning, tuned["file_checksums"], ref["file_checksums"]["paired_summary.csv"]


def load_pipeline(path, checksum, dev, params, choice=None):
    bundle = joblib.load(verified(path, checksum))
    pipe = bundle["pipeline"]
    prep, model = pipe["preprocess"], pipe["model"]
    check(bundle["features"] == dev.predictors == list(prep.feature_names_in_)
          and (bundle["target"], bundle["observation_hours"], bundle["outcome_end_hours"])
          == (TARGET, 24, 168) and list(model.classes_) == [0, 1]
          and len(prep.get_feature_names_out()) == model.n_features_in_
          and all(model.get_params()[k] == v for k, v in params.items()),
          "Model features, classes, windows or parameters changed")
    if choice is None:
        check(bundle["purpose"] == "development fold" and bundle["threshold"] is None,
              "Expected a saved development fold")
    else:
        check(bundle["selection"] == choice and bundle["threshold"] == choice["threshold"]
              and bundle["purpose"] == "frozen internal evaluation", "Wrong frozen bundle")
    return pipe


def column_map(prep):
    """Map fitted columns to their source, including every one-hot level and flag."""
    numeric = list(prep.numeric_)
    source = numeric * 2
    kind = ["value"] * len(numeric) + ["missing"] * len(numeric)
    for name, levels in zip(prep.categorical_, getattr(prep.encoder_, "categories_", []), strict=True):
        source.extend([name] * len(levels))
        kind.extend(["category"] * len(levels))
    names = prep.get_feature_names_out().tolist()
    check(len(set(names)) == len(names) == len(source) and set(source) == set(prep.kept_),
          "Incomplete fitted-column map")
    return pd.DataFrame({"column": names, "feature": source, "kind": kind})


def aggregate_shap(phi, mapping):
    """Combine signed terms within a row BEFORE taking absolute magnitudes."""
    check(phi.shape[1] == len(mapping), "Attribution width mismatch")
    return pd.DataFrame(phi.T, index=mapping.feature).groupby(level=0, sort=False).sum().T


def rank_importance(net, encoded):
    gain = encoded.groupby("feature").total_gain.sum()
    table = net.abs().mean().rename("mean_abs_shap").to_frame().join(gain)
    check(table.notna().all().all() and gain.sum() > 0, "Missing feature or gain")
    for key, col in [("shap_rank", "mean_abs_shap"), ("gain_rank", "total_gain")]:
        table[key] = table[col].rank(method="min", ascending=False).astype(int)
    table["gain_share"] = table.total_gain / gain.sum()
    return table.rename_axis("feature").sort_values(["shap_rank", "feature"])


def explain(pipe, x, cfg, expected=None):
    """Native exact TreeSHAP in margin units. No row-level results are exported."""
    prep, model = pipe["preprocess"], pipe["model"]
    matrix = prep.transform(x)
    booster = model.get_booster()
    mapping = column_map(prep)
    check(model.get_params()["objective"] == "binary:logistic" and np.isfinite(matrix).all()
          and booster.num_features() == len(mapping) and booster.feature_names is None,
          "Expected dense ordered XGBoost inputs")
    data = xgb.DMatrix(matrix, nthread=1)
    terms = booster.predict(data, pred_contribs=True, approx_contribs=False).astype(float)
    check(terms.shape == (len(x), len(mapping) + 1) and np.isfinite(terms).all()
          and np.ptp(terms[:, -1]) == 0, "Invalid SHAP terms or baseline")
    phi, bias = terms[:, :-1], float(terms[0, -1])
    net = aggregate_shap(phi, mapping)
    raw = booster.predict(data, output_margin=True)
    prob = pipe.predict_proba(x)[:, 1]
    score = bias + net.sum(axis=1).to_numpy()
    errors = {"margin_error": float(np.max(np.abs(score - raw))),
              "sum_error": float(np.max(np.abs(score - terms.sum(axis=1)))),
              "probability_error": float(np.max(np.abs(expit(score) - prob)))}
    check(errors["margin_error"] <= cfg["margin_atol"] and errors["sum_error"] <= 1e-10
          and errors["probability_error"] <= cfg["probability_atol"], "SHAP reconstruction failed")
    if expected is not None:
        check(np.array_equal(prob, expected), "XGBoost fold differs from saved OOF probabilities")
    splits = booster.get_score(importance_type="total_gain")
    gains = [splits.get(f"f{i}", 0.0) for i in range(len(mapping))]
    check(np.isclose(sum(gains), sum(splits.values())), "Unmapped gain")
    encoded = mapping.assign(mean_abs_shap=np.abs(phi).mean(axis=0), total_gain=gains)
    return net, encoded, rank_importance(net, encoded), {
        **errors, "n": len(x), "baseline": bias, "encoded": len(mapping), "retained": net.shape[1]}


def dependence(values, contributions, bins, minimum):
    """Keep identical values together, merge sparse bins and suppress small missing groups."""
    check(minimum >= 2 and bins >= 1, "Invalid aggregation settings")
    frame = pd.DataFrame({"value": np.asarray(values, float), "shap": np.asarray(contributions, float)})
    observed = frame.loc[np.isfinite(frame.value)]
    missing = frame.loc[~np.isfinite(frame.value)]
    groups = []
    if len(observed) >= minimum:
        # Rank by midpoint to keep common values (e.g. 24 hours) in their own bin.
        mid = (observed.value.rank(method="average") - 0.5) / len(observed)
        groups = [g for _, g in observed.groupby(np.floor(bins * mid))]
        i = 0
        while i < len(groups):
            if len(groups[i]) < minimum:
                j = i if i + 1 < len(groups) else i - 1
                groups[j:j+2] = [pd.concat(groups[j:j+2])]
                i = j
            else:
                i += 1
    rows = [{"bin": i, "patients": len(g), "median_value": g.value.median(),
             "mean_shap": g.shap.mean()} for i, g in enumerate(groups, 1)]
    if len(missing) >= minimum:
        rows.append({"bin": 0, "patients": len(missing), "median_value": np.nan,
                     "mean_shap": missing.shap.mean()})
    return pd.DataFrame(rows, columns=["bin", "patients", "median_value", "mean_shap"])


def clinical_groups(net, plan, deltas):
    groups = {k: plan[k + "_remove"] for k in "CDF"}
    groups["E"] = groups["C"] + groups["D"]
    rows = []
    for key in "CDEF":
        cols = [c for c in groups[key] if c in net]
        check(set(groups[key]) - set(cols) == ({"creatinine_slope"} if key in "CE" else set()),
              "Unexpected retained ablation features")
        rows.append({"variant": key, "features": ",".join(cols),
                     "mean_abs_shap": net[cols].sum(axis=1).abs().mean(),
                     "delta_ap": deltas.at[key, "average_precision_mean"]})
    return pd.DataFrame(rows)


def coefficients(pipe):
    """Log-odds contrasts use the actual fold-specific scale and clipping limits."""
    prep = pipe["preprocess"]
    weights = pd.Series(pipe["model"].coef_[0], index=prep.get_feature_names_out())
    rows = []
    for i, name in enumerate(prep.numeric_):
        beta = weights[name]
        unit = "1 SD"
        if name in BINARY:
            low, high = prep.lower_[name], prep.upper_[name]
            beta *= (np.clip(1, low, high) - np.clip(0, low, high)) / prep.scaler_.scale_[i]
            unit = "0 to 1"
        rows.append((name, unit, beta))
        flag = name + "__missing"
        rows.append((flag, "indicator", weights[flag]))
    # Full one-hot coding has no reference level. Omit race-level estimates.
    rows.append(("gender", "F vs M", weights["gender_F"] - weights["gender_M"]))
    return pd.DataFrame(rows, columns=["feature", "contrast", "beta"])


def summarize_lr(folds):
    grouped = folds.groupby(["feature", "contrast"]).beta
    table = grouped.agg(folds="count", median="median", low="min", high="max",
                        positive=lambda v: (v > 0).sum(), negative=lambda v: (v < 0).sum())
    table["zero"] = table.folds - table.positive - table.negative
    table["odds_ratio"] = np.exp(table["median"])
    return table.reset_index()


def fold_results(dev, tuning, hashes, params, cfg):
    expected = dev.rows[["subject_id", TARGET]].assign(fold=dev.folds)
    probabilities = {}
    for name in ("xgboost", "lr"):
        rel = f"{name}/oof_predictions.csv"
        oof = read_csv(verified(tuning / rel, hashes[rel]))
        validate_oof(oof, expected, ["probability"])
        probabilities[name] = oof.probability.to_numpy()
    ranks, betas, checks = [], [], []
    for fold in range(1, N_FOLDS + 1):
        mask = dev.folds.eq(fold)
        x = dev.rows.loc[mask, dev.predictors]
        pipes = {}
        for name in probabilities:
            rel = f"{name}/models/fold_{fold}.joblib"
            pipes[name] = load_pipeline(tuning / rel, hashes[rel], dev, params[name])
        _, _, importance, audit = explain(pipes["xgboost"], x, cfg, probabilities["xgboost"][mask])
        checks.append({"fold": fold, **audit})
        ranks.append(importance[["mean_abs_shap", "shap_rank"]].reset_index().assign(fold=fold))
        lr = pipes["lr"]
        logits = np.einsum("ij,j->i", lr["preprocess"].transform(x), lr["model"].coef_[0])
        prob = expit(logits + lr["model"].intercept_[0])
        check(np.allclose(prob, probabilities["lr"][mask], rtol=0, atol=1e-10),
              "LR fold differs from saved OOF probabilities")
        betas.append(coefficients(lr).assign(fold=fold))
    ranks, betas = pd.concat(ranks), pd.concat(betas)
    stability = ranks.groupby("feature").shap_rank.agg(
        folds="count", median_rank="median", best_rank="min", worst_rank="max",
        top_k=lambda s: (s <= cfg["top_k"]).sum())
    return ranks, stability, betas, summarize_lr(betas), checks


def run_interpretation(root, run_id, *, reuse=False):
    root = Path(root)
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id), "Invalid run ID")
    out = root / "experiments" / STAGE / run_id
    if out.exists() and not reuse:
        raise FileExistsError("Choose a new run ID to preserve existing results")
    info, choice, tuning, hashes, delta_hash = sources(root)
    cfg = info["settings"]
    inputs = {"stage": STAGE, "run_id": run_id, **info}
    if out.exists():
        record = read_json(out / "manifest.json")
        check(all(record[k] == v for k, v in inputs.items()), "Interpretation inputs changed")
        check(record["fits"] == record["test_prediction_passes"] == 0
              and file_checksums(out) == record["file_checksums"], "Saved interpretation checksum changed")
        print(f"Verified {STAGE}/{run_id} · aggregates and source manifests only")
        return out

    # The Step 04 loader reads only the train/validation splits and saved CV assignments.
    # Do not iterate Development.iter_folds(), which would refit preprocessing.
    dev = saved_development(root / "data/mimiciv_3_1/releases", choice["data"])
    params = read_json(verified(tuning / "best_params.json", hashes["best_params.json"]))
    check(params["xgboost"] == choice["params"] and params["lr"]["penalty"] == "l2",
          "Tuned parameters changed")
    final = root / "experiments" / cfg["source_run"]
    meta = read_json(verified(final / "feature_metadata.json", info["metadata_sha256"]))
    pipe = load_pipeline(final / "model.joblib", info["model_sha256"], dev, choice["params"], choice)
    expected = feature_metadata(pipe["preprocess"], dev.rows)
    check(meta == {**expected, "fit_partition": "development"}, "Fitted preprocessing changed")
    x = dev.rows[dev.predictors]
    net, encoded, importance, audit = explain(pipe, x, cfg)
    bins = pd.concat([dependence(x[name], net[name], cfg["max_bins"], cfg["min_bin_size"])
                      .assign(feature=name) for name in cfg["dependence"]], ignore_index=True)
    deltas = root / "experiments" / cfg["ablation_run"] / "paired_summary.csv"
    groups = clinical_groups(net, read_json(root / PROTOCOL)["secondary_analyses"]["ablation"],
                             read_csv(verified(deltas, delta_hash)).set_index("variant"))
    ranks, stability, betas, lr, checks = fold_results(dev, tuning, hashes, params, cfg)
    check(set(stability.index) == set(importance.index) and stability.folds.eq(N_FOLDS).all()
          and sum(row["n"] for row in checks) == len(x), "Incomplete fold coverage")
    tables = {"encoded": encoded, "importance": importance.join(stability).reset_index(),
              "groups": groups, "dependence": bins, "fold_ranks": ranks,
              "lr_folds": betas, "lr_summary": lr}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".interpretation-") as tmp:
        work = Path(tmp)
        for name, table in tables.items():
            table.to_csv(work / f"{name}.csv", index=False)
        write_json(work / "manifest.json", {
            **inputs, **source_record(), "created_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "fits": 0, "test_prediction_passes": 0,
            "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn",
                                                 "joblib", "xgboost", "matplotlib")},
            "method": "Exact native TreeSHAP on raw margins. Sum signed terms before mean absolute value.",
            "ranking": "Descending with minimum rank for ties. Include unused columns as zero gain.",
            "binning": "Quantile midranks, merged sparse bins. Bin zero is missing if large enough.",
            "scope": "Development only. The hour-24 urine timing caveat applies.",
            "lr_params": params["lr"], "final": audit, "fold_checks": checks,
            "file_checksums": file_checksums(work),
        })
        out.mkdir()
        work.replace(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    result = run_interpretation(Path.cwd(), args.run_id, reuse=args.reuse)
    print(read_csv(result / "importance.csv").head(15).round(4).to_string(index=False))
