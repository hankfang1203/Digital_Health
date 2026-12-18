"""Sklearn transformer fitted independently inside every training fold."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


class TabularPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, missing_limit=0.2):
        self.missing_limit = missing_limit

    def fit(self, X, y=None):
        X = X.replace([np.inf, -np.inf], np.nan)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.kept_ = [c for c in X if X[c].isna().mean() <= self.missing_limit and X[c].notna().any()]
        if not self.kept_:
            raise ValueError("No features survive the training-fold missingness rule")
        self.categorical_ = [c for c in self.kept_ if c in {"gender", "race"}]
        self.numeric_ = [c for c in self.kept_ if c not in self.categorical_]
        numeric = X[self.numeric_].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)
        self.lower_ = numeric.quantile(0.01)
        self.upper_ = numeric.quantile(0.99)
        self.medians_ = numeric.median()
        self.scaler_ = StandardScaler()
        if self.numeric_:
            self.scaler_.fit(numeric.clip(self.lower_, self.upper_, axis=1).fillna(self.medians_))
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        if self.categorical_:
            self.encoder_.fit(X[self.categorical_].fillna("UNKNOWN").astype(str))
        return self

    def transform(self, X):
        check_is_fitted(self, "kept_")
        missing = set(self.feature_names_in_) - set(X.columns)
        if missing:
            raise ValueError(f"Missing required inference columns: {sorted(missing)}")
        chunks = []
        if self.numeric_:
            numeric = X[self.numeric_].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)
            chunks.extend([self.scaler_.transform(numeric.clip(self.lower_, self.upper_, axis=1).fillna(self.medians_)), numeric.isna().to_numpy(float)])
        if self.categorical_:
            chunks.append(self.encoder_.transform(X[self.categorical_].fillna("UNKNOWN").astype(str)))
        return np.concatenate(chunks, axis=1)

    def get_feature_names_out(self, input_features=None):
        names = self.numeric_ + [c + "__missing" for c in self.numeric_]
        if self.categorical_:
            names += self.encoder_.get_feature_names_out(self.categorical_).tolist()
        return np.asarray(names, dtype=object)
