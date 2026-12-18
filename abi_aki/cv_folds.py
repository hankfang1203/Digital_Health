"""Build five stratified train/validation folds with independently fitted preprocessing.

Run from the Digital_Health repository root.

    # First build for updated_v1 using release v1
    .venv/bin/python -m abi_aki.cv_folds

    # Rebuild in a new directory when the default folds already exist
    .venv/bin/python -m abi_aki.cv_folds --output data/mimiciv_3_1/releases/cv/v1/updated_v1_rerun

    # Build the reference cohort separately
    .venv/bin/python -m abi_aki.cv_folds --variant original

Use --release to select another source release. The default destination is
data/mimiciv_3_1/releases/cv/v1/updated_v1/. Existing folders are never overwritten.
Each fold contains split/ and split+transformed/ train and validation files.
The script leaves the test split untouched and does not train a model.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .exports import IDS, check, digest
from .features import feature_groups
from .preprocessing import TabularPreprocessor
from .release import (
    TARGET, VARIANTS, feature_metadata, read_csv, read_json, transformed_rows, write_variant,
)

N_FOLDS = 5
SEED = 42
READY = "split+transformed"


def development_rows(release, variant, manifest, predictors):
    def verified(name):
        path = release / name
        check(digest(path) == manifest["file_checksums"][name], f"Release checksum mismatch for {name}")
        return path

    parts = []
    for split in ("train", "validation"):
        rows = read_csv(verified(f"{variant}/split/{split}.csv"))
        check(list(rows) == [*IDS, *predictors, TARGET], "Unexpected release columns")
        parts.append(rows.assign(source_split=split))
    frame = pd.concat(parts, ignore_index=True).sort_values("subject_id").reset_index(drop=True)
    check(frame[IDS].notna().all().all() and frame.subject_id.is_unique and frame.stay_id.is_unique,
          "Expected one index stay per patient")
    check(set(frame[TARGET]) == {0, 1} and frame[TARGET].value_counts().min() >= N_FOLDS,
          "Need at least five patients in each AKI class")
    # Consult only IDs and partition names from the shared assignment file.
    assignments = pd.read_csv(verified(manifest["assignment_file"]), usecols=["subject_id", "split"])
    check(assignments.subject_id.is_unique, "Duplicate release patient")
    assigned = frame.subject_id.map(assignments.set_index("subject_id").split)
    check(assigned.equals(frame.source_split), "Development patient has a conflicting release assignment")
    return frame.drop(columns="source_split")


def validation_folds(frame):
    fold = pd.Series(0, index=frame.index, dtype=int)
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for number, (_, val) in enumerate(splitter.split(frame, frame[TARGET]), 1):
        check(fold.iloc[val].eq(0).all(), "Repeated validation patient")
        fold.iloc[val] = number
    check(fold.gt(0).all(), "Missing validation assignment")
    return fold


def verify_fold(folder, parts, predictors, limit):
    """Check saved tables against a training-only fit and return the verified inputs."""
    train = parts["train"]
    refit = TabularPreprocessor(limit).fit(train[predictors])
    ready = folder / READY
    check(read_json(ready / "feature_metadata.json") == feature_metadata(refit, train),
          "Saved preprocessing differs from a training-only fit")
    tables = {}
    for name, rows in parts.items():
        pd.testing.assert_frame_equal(
            rows, read_csv(folder / "split" / f"{name}.csv"), check_dtype=False, check_exact=True,
        )
        tables[name] = read_csv(ready / f"{name}.csv")
        pd.testing.assert_frame_equal(
            transformed_rows(refit, rows, predictors), tables[name],
            check_dtype=False, rtol=1e-12, atol=1e-12,
        )
    return refit, tables


def build_folds(release, variant="updated_v1", output=None):
    release = Path(release).resolve()
    check(variant in VARIANTS, "Unknown preprocessing variant")
    dest = Path(output).resolve() if output else release.parent / "cv" / release.name / variant
    check(not dest.is_relative_to(release), "Keep folds outside the source release")
    check(not dest.exists(), "Fold directory already exists. Use --output for a new copy.")
    manifest = read_json(release / "manifest.json")
    limit = manifest["missing_fraction_limit"]
    predictors = feature_groups()["advanced"]
    frame = development_rows(release, variant, manifest, predictors)
    folds = validation_folds(frame)
    report = [
        f"# {variant} · {release.name} · Five-fold cross-validation", "",
        f"Training and validation contribute {len(frame):,} development patients. "
        f"StratifiedKFold shuffles patients sorted by subject ID using seed {SEED} and stratifies by AKI. "
        "Each patient serves as validation once and training four times. Test patients are excluded.", "",
        "| Fold | Train | Train AKI | Validation | Validation AKI | Retained predictors | Model inputs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".folds-") as tmp:
        stage = Path(tmp)
        frame[IDS].assign(validation_fold=folds).to_csv(stage / "fold_assignments.csv", index=False)
        for number in range(1, N_FOLDS + 1):
            val = folds.eq(number)
            parts = {"train": frame.loc[~val].reset_index(drop=True),
                     "validation": frame.loc[val].reset_index(drop=True)}
            folder = stage / f"fold_{number}"
            info = write_variant(folder, parts, predictors, limit)
            (folder / "transformed").rename(folder / READY)
            verify_fold(folder, parts, predictors, limit)
            train, valid = (info["partitions"][s] for s in ("train", "validation"))
            report.append(
                f"| {number} | {train['patients']:,} | {train['aki_positive']:,} ({train['aki_prevalence']:.2%}) "
                f"| {valid['patients']:,} | {valid['aki_positive']:,} ({valid['aki_prevalence']:.2%}) "
                f"| {info['retained_predictors']} | {info['transformed_predictors']} |"
            )
        report.extend([
            "", "## Using a fold", "",
            "- Select one fold and use its train and validation files together. Repeat for all five folds.",
            "- `split/` preserves the clinical predictors, identifiers and label in the same row order.",
            f"- `{READY}/` contains model inputs and the target `aki_label`. Remove the target from X.",
            f"- Each fold fits the {limit:.0%} missingness filter, clipping, imputation, scaling and encoding "
            "on its own training patients. Its transformer and feature metadata belong to that fold only.",
            "- Use `fold_assignments.csv` for patient linkage. Never include identifiers in model inputs.",
            "- After model selection, refit preprocessing and the model on all development patients. "
            "Apply that fit to the untouched test split for final evaluation.", "",
        ])
        (stage / "README.md").write_text("\n".join(report), encoding="utf-8")
        dest.mkdir()
        stage.replace(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", type=Path, default=Path("data/mimiciv_3_1/releases/v1"))
    parser.add_argument("--variant", choices=VARIANTS, default="updated_v1")
    parser.add_argument("--output", type=Path, help="New directory for the five folds")
    args = parser.parse_args()
    print(build_folds(args.release, args.variant, args.output))


if __name__ == "__main__":
    main()
