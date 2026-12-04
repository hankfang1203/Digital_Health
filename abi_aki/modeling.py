"""Patient-disjoint experiments, training-only CV, validation model/threshold choice."""

import importlib.metadata
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from .data_audit import write_json
from .config import PREPROCESS_KEYS, validate_config
from .features import feature_groups
from .preprocessing import TabularPreprocessor
from .readiness import ELIGIBILITY_STATUSES, SCORABLE, read_training_data, require_trainable
from .storage import prepared_metadata_path


class BalancedXGBoost(ClassifierMixin, BaseEstimator):
    """Estimate imbalance within fit, so validation fold labels never set weights."""
    def __init__(self, max_depth=3, learning_rate=0.05, n_estimators=150, seed=42, n_jobs=1):
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.seed = seed
        self.n_jobs = n_jobs

    def fit(self, X, y):
        from xgboost import XGBClassifier
        y = np.asarray(y)
        self.model_ = XGBClassifier(max_depth=self.max_depth, learning_rate=self.learning_rate,
            n_estimators=self.n_estimators, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=float((y == 0).sum() / (y == 1).sum()),
            random_state=self.seed, n_jobs=self.n_jobs, eval_metric="logloss", tree_method="hist")
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


class BalancedMLP(ClassifierMixin, BaseEstimator):
    """Feed-forward network with three hidden layers; class-balanced sample weights from the training fold only."""
    def __init__(self, hidden_layer_sizes=(64, 32, 16), alpha=1e-3, learning_rate_init=1e-3, max_iter=500, seed=42):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.seed = seed

    def fit(self, X, y):
        from sklearn.neural_network import MLPClassifier
        from sklearn.utils.class_weight import compute_sample_weight
        if len(self.hidden_layer_sizes) != 3:
            raise ValueError("BalancedMLP is specified with exactly three hidden layers")
        y = np.asarray(y)
        self.model_ = MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes, activation="relu", solver="adam",
                                    alpha=self.alpha, learning_rate_init=self.learning_rate_init, max_iter=self.max_iter,
                                    early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=self.seed)
        self.model_.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        self.classes_ = self.model_.classes_
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


def model_spec(name, config):
    seed, jobs = config["seed"], config["n_jobs"]
    if name == "lr":
        return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed), {"model__C": [0.1, 1, 10]}
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=jobs), {
            "model__max_depth": [5, None], "model__min_samples_leaf": [3, 10]}
    if name == "xgboost":
        importlib.metadata.version("xgboost")
        return BalancedXGBoost(seed=seed, n_jobs=jobs), {"model__max_depth": [2, 4], "model__learning_rate": [0.03, 0.1]}
    if name == "mlp":
        return BalancedMLP(seed=seed), {"model__hidden_layer_sizes": [(64, 32, 16), (128, 64, 32)], "model__alpha": [1e-4, 1e-2]}
    raise ValueError(f"Unsupported model {name}")


def patient_split(frame, config):
    if frame.subject_id.duplicated().any():
        raise ValueError("Expected one index ICU row per patient; cannot split duplicate subjects")
    if frame.subject_id.isna().any() or frame.stay_id.isna().any() or frame.stay_id.duplicated().any():
        raise ValueError("Patient and stay IDs must be nonmissing and stay IDs unique")
    if frame.aki_label.isna().any() or set(frame.aki_label.unique()) != {0, 1}:
        raise ValueError("Splitting requires observed binary outcomes with both classes")
    if frame.aki_label.value_counts().min() < 10:
        raise ValueError("At least ten patients per class required for train/validation/test splitting")
    dev, test = train_test_split(frame.index, test_size=config["test_fraction"], stratify=frame.aki_label, random_state=config["seed"])
    train, val = train_test_split(dev, test_size=config["validation_fraction"] / (1 - config["test_fraction"]),
                                  stratify=frame.loc[dev, "aki_label"], random_state=config["seed"])
    split = pd.Series(index=frame.index, dtype="object")
    for name, index in [("train", train), ("validation", val), ("test", test)]:
        if frame.loc[index, "aki_label"].nunique() < 2:
            raise ValueError(f"{name} must contain both classes")
        split.loc[index] = name
    return split


def choose_threshold(y, probability):
    fpr, tpr, thresholds = roc_curve(y, probability)
    finite = np.isfinite(thresholds) & (thresholds >= 0) & (thresholds <= 1)
    thresholds = thresholds[finite]
    objective = (tpr - fpr)[finite]
    return float(thresholds[np.argmax(objective)])


def training_data(prepared):
    frame, report = read_training_data(prepared)
    require_trainable(report)
    return frame


def train(prepared, output, config, quick=False):
    validate_config(config)
    output = Path(output)
    if (output / "experiment.json").exists() or (output / "models").exists():
        raise FileExistsError("Choose a new run directory; do not overwrite a trained experiment")
    source_config = json.loads(prepared_metadata_path(prepared, "config.json").read_text())
    for key in PREPROCESS_KEYS:
        if config[key] != source_config.get(key):
            raise ValueError(f"Prepared data/config mismatch: {key}")
    data = training_data(prepared)
    for key in ["observation_hours", "outcome_end_hours", "feature_schema_version"]:
        if not data[key].eq(config[key]).all():
            raise ValueError(f"Feature table has inconsistent {key}")
    split = patient_split(data, config)
    data["split"] = split
    train_rows = data.loc[split.eq("train")]
    val_rows = data.loc[split.eq("validation")]
    folds = min(config["cv_folds"], int(train_rows.aki_label.value_counts().min()))
    if folds < 2:
        raise ValueError("Not enough training cases for cross-validation")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config["seed"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir()
    data[["subject_id", "stay_id", "aki_label", "split"]].to_csv(output / "split.csv", index=False)
    fitted, summaries, skipped = {}, [], []
    for group in config["feature_sets"]:
        columns = feature_groups()[group]
        for name in config["models"]:
            key = f"{group}__{name}"
            try:
                estimator, grid = model_spec(name, config)
            except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
                skipped.append({"experiment": key, "reason": f"missing dependency: {exc}"})
                continue
            if quick:
                grid = {k: v[:1] for k, v in grid.items()}
                if "n_estimators" in estimator.get_params():
                    estimator.set_params(n_estimators=30)
            pipeline = Pipeline([("preprocess", TabularPreprocessor(config["missing_fraction_limit"])), ("model", estimator)])
            search = GridSearchCV(pipeline, grid, scoring=config["selection_metric"], cv=cv,
                                  n_jobs=config["n_jobs"], error_score="raise", refit=True)
            print(f"Training {key}: {len(train_rows)} train, {len(val_rows)} validation, {folds} CV folds", flush=True)
            search.fit(train_rows[columns], train_rows.aki_label)
            pipeline = search.best_estimator_
            retained = pipeline.named_steps["preprocess"].kept_
            retained_dynamic = sorted(set(retained) & set(feature_groups()["dynamic_only"]))
            varying_dynamic = [column for column in retained_dynamic if train_rows[column].nunique(dropna=False) > 1]
            if group == "advanced" and not varying_dynamic:
                skipped.append({"experiment": key, "reason": "No informative dynamic features survive training filtering; not a valid ablation"})
                continue
            probabilities = pipeline.predict_proba(val_rows[columns])[:, 1]
            threshold = choose_threshold(val_rows.aki_label, probabilities)
            bundle = {"pipeline": pipeline, "features": columns, "threshold": threshold,
                      "config": config, "experiment": key, "positive_class": 1,
                      "target": "New AKI after ICU hour 24 through hour 168", "feature_groups": feature_groups(), "feature_set": group}
            joblib.dump(bundle, output / "models" / f"{key}.joblib")
            pd.DataFrame(search.cv_results_).to_csv(output / f"cv_{key}.csv", index=False)
            summary = {"experiment": key, "validation_average_precision": float(average_precision_score(val_rows.aki_label, probabilities)),
                       "threshold": threshold, "threshold_source": "validation_youden", "best_params": search.best_params_,
                       "cv_average_precision": float(search.best_score_), "retained_features": retained, "retained_dynamic_features": retained_dynamic,
                       "varying_dynamic_features": varying_dynamic}
            summaries.append(summary)
            fitted[key] = bundle
    if not summaries:
        raise ValueError("No experiment could be trained")
    exploratory = set(config.get("exploratory_models", []))
    candidates = [s for s in summaries if s["experiment"].split("__")[1] not in exploratory]
    if not candidates:
        raise ValueError("Only exploratory models were trained; nothing eligible for model selection")
    # Exploratory models (e.g. the 3-hidden-layer NN) are evaluated and reported separately, never auto-selected.
    winner = max(candidates, key=lambda x: x["validation_average_precision"])["experiment"]
    # Freeze all choices BEFORE obtaining any test probabilities.
    metadata = {"status": "trained", "selected_experiment": winner, "selection_source": "validation_average_precision",
                "experiments": summaries, "skipped": skipped, "config": config, "quick_mode": quick,
                "exploratory_models": sorted(exploratory),
                "probabilities": "predict_proba[:,1]; class-weighted models, not post-hoc recalibrated",
                "versions": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scikit-learn", "joblib"]}}
    write_json(output / "experiment.json", metadata)
    joblib.dump(fitted[winner], output / "selected_model.joblib")
    predictions = []
    for name, bundle in fitted.items():
        result = data[["subject_id", "stay_id", "aki_label", "split"]].copy()
        result["probability"] = bundle["pipeline"].predict_proba(data[bundle["features"]])[:, 1]
        result["prediction"] = (result.probability >= bundle["threshold"]).astype(int)
        result["threshold"] = bundle["threshold"]
        result["experiment"] = name
        predictions.append(result)
    pd.concat(predictions).to_csv(output / "predictions.csv", index=False)
    return metadata


def infer(model_path, features_path, output, feature_set=None):
    bundle = joblib.load(model_path)
    saved_feature_set = bundle.get("feature_set", bundle["experiment"].split("__")[0])
    if feature_set is not None and feature_set != saved_feature_set:
        raise ValueError(f"Requested feature set {feature_set} differs from saved model {saved_feature_set}")
    frame = pd.read_csv(features_path)
    if frame.empty or frame.stay_id.isna().any() or frame.stay_id.duplicated().any():
        raise ValueError("Inference requires nonempty, unique stay rows")
    for key in ["observation_hours", "outcome_end_hours", "feature_schema_version"]:
        if key not in frame or not frame[key].eq(bundle["config"][key]).all():
            raise ValueError(f"Inference time-definition mismatch: {key}")
    missing = set(bundle["features"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required feature columns: {sorted(missing)}")
    result = frame[["subject_id", "stay_id", "prediction_time"]].copy()
    if "eligibility_status" not in frame or frame.eligibility_status.isna().any():
        raise ValueError("Inference requires baseline-only eligibility_status from extraction")
    if not set(frame.eligibility_status).issubset(ELIGIBILITY_STATUSES):
        raise ValueError("Unrecognized eligibility status; do not substitute future label_status")
    policy = bundle["config"].get("training_baseline", "landmark")
    eligible = frame.eligibility_status.isin(SCORABLE[policy])
    result["eligibility_status"] = frame.eligibility_status
    # Scored but flagged: no AKI known at hour 24, yet baseline not fully confirmable in real time.
    result["baseline_confirmed_at_prediction"] = frame.eligibility_status.eq("eligible")
    result["probability_aki"] = np.nan
    if eligible.any():
        result.loc[eligible, "probability_aki"] = bundle["pipeline"].predict_proba(frame.loc[eligible, bundle["features"]])[:, 1]
    result["threshold"] = bundle["threshold"]
    result["predicted_aki"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result.loc[eligible, "predicted_aki"] = (result.loc[eligible, "probability_aki"] >= bundle["threshold"]).astype(int)
    result["experiment"] = bundle["experiment"]
    result["feature_set"] = saved_feature_set
    result["observation_hours"] = bundle["config"]["observation_hours"]
    result["outcome_end_hours"] = bundle["config"]["outcome_end_hours"]
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    return result
