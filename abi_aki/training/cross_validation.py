"""Fit and replay models on the same patient-disjoint validation folds."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from ..exports import check
from ..release import TARGET
from .data_loader import native_inputs
from .evaluation import fold_scores, validate_oof
from .models import build_model


def fit_predict(model, inputs, y, *, serial_forest=False):
    """Fit one fold and return checked positive-class probabilities."""
    model.fit(inputs["train"], y)
    check(list(model.classes_) == [0, 1], "Unexpected class order")
    if serial_forest and isinstance(model, RandomForestClassifier):
        # Sum trees in a fixed order. Parallel reduction can break tied ranks by one ULP.
        model.set_params(n_jobs=1)
    # Promote float32 outputs before CSV serialization so reloads preserve every cutoff.
    p = model.predict_proba(inputs["validation"])[:, 1].astype(np.float64)
    check(np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all(), "Invalid fold probabilities")
    if hasattr(model, "coef_"):
        # Independent sums also check macOS BLAS builds that raise floating-point flags.
        from scipy.special import expit

        logits = np.einsum("ij,j->i", inputs["validation"], model.coef_[0]) + model.intercept_[0]
        np.testing.assert_allclose(p, expit(logits), atol=1e-12, rtol=0)
    return p


def save_and_verify(model, processor, parts, predictors, path, p):
    """Save a fitted pipeline and verify its raw-row replay against the saved inputs."""
    pipeline = Pipeline([("preprocess", processor), ("model", model)])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "features": predictors, "target": TARGET,
                 "observation_hours": 24, "outcome_end_hours": 168, "threshold": None,
                 "purpose": "development fold"}, path, compress=3)
    saved = joblib.load(path)
    replay = saved["pipeline"].predict_proba(parts["validation"][predictors])[:, 1]
    np.testing.assert_allclose(p, replay, atol=1e-10, rtol=1e-10)


def run_cv(dev, config, output):
    output = Path(output)
    names = list(config["models"])
    expected = dev.rows[["subject_id", TARGET]].assign(fold=dev.folds)
    predictions, scores = [], []
    for number, parts, transformer, tables in dev.iter_folds():
        encoded = {s: table.drop(columns=TARGET).to_numpy() for s, table in tables.items()}
        val = parts["validation"]
        rows = val[["subject_id", TARGET]].assign(fold=number)
        for name, params in config["models"].items():
            prep, inputs = transformer, encoded
            if name == "catboost":
                prep, inputs = native_inputs(parts, transformer, tables)
            model = build_model(name, params, config["seed"], config["threads"], transformer.categorical_)
            path = output / name / "models" / f"fold_{number}.joblib"
            p = fit_predict(model, inputs, parts["train"][TARGET],
                            serial_forest=config.get("serial_forest_prediction", False))
            save_and_verify(model, prep, parts, dev.predictors, path, p)
            rows[name] = p
            scores.append({"model": name, "fold": number, "train_n": len(parts["train"]),
                           "validation_n": len(val), "positive_n": int(val[TARGET].sum()),
                           "inputs": inputs["train"].shape[1], **fold_scores(val[TARGET], p)})
        predictions.append(rows)
        print(f"Fold {number} · {len(val)} validation patients · {len(names)} models saved and verified",
              flush=True)
    oof = pd.concat(predictions).sort_values("subject_id").reset_index(drop=True)
    validate_oof(oof, expected, names)
    scores = pd.DataFrame(scores)
    for name in names:
        scores.loc[scores.model.eq(name)].to_csv(output / name / "fold_metrics.csv", index=False)
        path = output / name / "oof_predictions.csv"
        values = oof[["subject_id", "fold", TARGET, name]].rename(columns={name: "probability"})
        values.to_csv(path, index=False)
        pd.testing.assert_frame_equal(values, pd.read_csv(path, float_precision="round_trip"),
                                      check_exact=True)
    return scores, oof
