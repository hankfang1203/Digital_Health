"""Unweighted classifiers with common seeds and explicit CPU limits."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

NAMES = {"lr": "Logistic regression", "rf": "Random forest",
         "xgboost": "XGBoost", "catboost": "CatBoost"}


def build_model(name, params, seed, threads, categories=()):
    if name == "lr":
        return LogisticRegression(random_state=seed, **params)
    if name == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=threads, **params)
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(random_state=seed, n_jobs=threads, **params)
    if name == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(random_seed=seed, thread_count=threads,
                                  cat_features=list(categories), allow_writing_files=False,
                                  verbose=False, **params)
    raise ValueError(f"Unknown model {name}")
