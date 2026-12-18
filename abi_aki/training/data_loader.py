"""Read the fixed development folds. The test CSV is never an input."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

from ..cv_folds import N_FOLDS, SEED, development_rows, validation_folds, verify_fold
from ..exports import IDS, check, digest
from ..features import feature_groups
from ..preprocessing import TabularPreprocessor
from ..release import TARGET, read_csv, read_json


@dataclass
class Development:
    rows: pd.DataFrame
    folds: pd.Series
    predictors: list
    folder: Path
    limit: float
    provenance: dict

    def iter_folds(self):
        for number in range(1, N_FOLDS + 1):
            val = self.folds.eq(number)
            parts = {"train": self.rows.loc[~val].reset_index(drop=True),
                     "validation": self.rows.loc[val].reset_index(drop=True)}
            folder = self.folder / f"fold_{number}"
            transformer, tables = verify_fold(folder, parts, self.predictors, self.limit)
            yield number, parts, transformer, tables


def load_development(releases, config):
    release = Path(releases) / config["release"]
    variant = config["variant"]
    folder = release.parent / "cv" / release.name / variant
    manifest = read_json(release / "manifest.json")
    check(manifest["dataset_version"] == "3.1" and manifest["release_id"] == release.name,
          "Expected the specified MIMIC-IV 3.1 release")
    predictors = feature_groups()["advanced"]
    # Verifies the train, validation and assignment hashes. Every patient must match
    # their original train/validation assignment, excluding test IDs by construction.
    rows = development_rows(release, variant, manifest, predictors)
    folds = validation_folds(rows)
    assignments = read_csv(folder / "fold_assignments.csv")
    expected = rows[IDS].assign(validation_fold=folds)
    check(expected.equals(assignments), "Saved folds disagree with development membership or seed")
    info = {
        "dataset_version": manifest["dataset_version"], "release": release.name,
        "variant": variant, "schema": manifest["feature_schema_version"], "fold_seed": SEED,
        "n_development": len(rows), "n_positive": int(rows[TARGET].sum()),
        "test_overlap": 0, "release_manifest_sha256": digest(release / "manifest.json"),
        "fold_assignments_sha256": digest(folder / "fold_assignments.csv"),
    }
    return Development(rows, folds, predictors, folder, manifest["missing_fraction_limit"], info)


def native_inputs(parts, transformer, tables):
    """Refit the identical numeric rules and pass the two raw categories to CatBoost."""
    cats = transformer.categorical_
    check(set(cats) == {"gender", "race"}, "Both native categories must survive training filtering")
    numeric = transformer.numeric_
    prep = ColumnTransformer([
        ("numeric", TabularPreprocessor(transformer.missing_limit), numeric),
        ("categorical", SimpleImputer(strategy="constant", fill_value="UNKNOWN"), cats),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    predictors = list(transformer.feature_names_in_)
    prep.fit(parts["train"][predictors])
    transformed = {}
    for split, raw in parts.items():
        native = prep.transform(raw[predictors])
        values = native.drop(columns=cats)
        np.testing.assert_allclose(values, tables[split][values.columns], rtol=1e-12, atol=1e-12)
        transformed[split] = native
    return prep, transformed
