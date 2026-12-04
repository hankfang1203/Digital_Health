"""Export and verify a local, patient-disjoint MIMIC-IV modeling release."""

import argparse
import json
import os
import platform
import re
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from .data_audit import write_json
from .exports import IDS, check, digest
from .features import feature_groups
from .modeling import patient_split
from .preprocessing import TabularPreprocessor


VARIANTS = ("original", "updated_v1")
PARTITIONS = ("train", "validation", "test")
TARGET = "aki_label"
RELEASE_SPLIT = {"train_fraction": 0.70, "validation_fraction": 0.15, "test_fraction": 0.15, "seed": 42}
INPUT_FILES = (
    "preprocessed_data.csv",
    "metadata/config.json",
    "metadata/feature_groups.json",
    "metadata/status.json",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    # Empty fields are missing. Preserve literal category names and float values.
    return pd.read_csv(path, float_precision="round_trip", keep_default_na=False, na_values=[""])


def load_inputs(prepared):
    frames, inputs, configs = {}, {}, {}
    for variant in VARIANTS:
        directory = prepared / variant
        checksums = {name: digest(directory / name) for name in INPUT_FILES}
        settings = read_json(directory / "metadata/config.json")
        status = read_json(directory / "metadata/status.json")
        check(
            settings["variant"] == variant and settings["dataset_version"] == "3.1",
            "Unexpected source variant or version",
        )
        check(
            status["status"] == "prepared_with_timing_caveat",
            "Expected verified clinical preprocessing output",
        )
        check(
            status["final_sha256"] == checksums["preprocessed_data.csv"],
            f"{variant} source checksum mismatch",
        )
        columns = read_json(directory / "metadata/feature_groups.json")["advanced"]
        frame = read_csv(directory / "preprocessed_data.csv")
        check(columns == feature_groups()["advanced"], f"{variant} predictor whitelist mismatch")
        check(list(frame) == [*IDS, *columns, TARGET], f"{variant} source schema mismatch")
        check(
            frame[IDS].notna().all().all() and frame.subject_id.is_unique and frame.stay_id.is_unique,
            f"{variant} requires one index stay per patient",
        )
        check(set(frame[TARGET]) == {0, 1}, f"{variant} requires observed binary labels and both classes")
        frames[variant] = frame
        inputs[variant] = checksums
        configs[variant] = settings
    check(
        len({(c["feature_schema_version"], c["missing_fraction_limit"]) for c in configs.values()}) == 1,
        "Variants must agree on feature schema and missingness cutoff",
    )
    return frames, inputs, configs


def assign_patients(frames, settings):
    patients = pd.concat([frame[[*IDS, TARGET]] for frame in frames.values()], ignore_index=True)
    # Collapse identical entries for shared patients. Reject differing stays or labels.
    patients = patients.drop_duplicates().sort_values("subject_id").reset_index(drop=True)
    check(
        patients.subject_id.is_unique, "Variants disagree on a shared patient's admission, stay or AKI label"
    )
    return patients.assign(split=patient_split(patients, settings))


def partition_rows(frame, assignments):
    partition = frame.subject_id.map(assignments.set_index("subject_id").split)
    check(partition.isin(PARTITIONS).all(), "A source patient is missing a split assignment")
    outputs = {name: frame.loc[partition.eq(name)].reset_index(drop=True) for name in PARTITIONS}
    for name, rows in outputs.items():
        check(set(rows[TARGET]) == {0, 1}, f"{name} must contain both AKI classes")
    return outputs


def describe(rows):
    positive = int(rows[TARGET].sum())
    return {
        "patients": len(rows),
        "aki_positive": positive,
        "aki_negative": len(rows) - positive,
        "aki_prevalence": positive / len(rows),
    }


def transformed_rows(transformer, rows, predictors):
    names = list(transformer.get_feature_names_out())
    check(
        len(names) == len(set(names)) and not (set(names) & {*IDS, TARGET}),
        "Unexpected transformed predictor names",
    )
    values = transformer.transform(rows[predictors])
    check(np.isfinite(values).all(), "Nonfinite transformed values")
    # Row order matches the corresponding untouched split for audit linkage.
    return pd.DataFrame(values, columns=names).assign(**{TARGET: rows[TARGET].to_numpy()})


def feature_metadata(transformer, train):
    return {
        "fit_partition": "train",
        "fit_rows": len(train),
        "input_predictors": list(transformer.feature_names_in_),
        "kept_predictors": transformer.kept_,
        "training_missing_fraction": train[transformer.feature_names_in_]
        .replace([np.inf, -np.inf], np.nan)
        .isna()
        .mean()
        .to_dict(),
        "output_predictors": list(transformer.get_feature_names_out()),
        "numeric_clip_percentiles": [1, 99],
        "numeric_lower": transformer.lower_.to_dict(),
        "numeric_upper": transformer.upper_.to_dict(),
        "numeric_median_before_clipping": transformer.medians_.to_dict(),
        "numeric_mean_after_clipping_and_imputation": dict(
            zip(transformer.numeric_, getattr(transformer.scaler_, "mean_", []))
        ),
        "numeric_scale": dict(zip(transformer.numeric_, getattr(transformer.scaler_, "scale_", []))),
        "category_vocabulary": {
            name: categories.tolist()
            for name, categories in zip(
                transformer.categorical_, getattr(transformer.encoder_, "categories_", [])
            )
        },
        "unknown_category_policy": "all zeros for that feature",
        "numeric_missing_indicators": [f"{name}__missing" for name in transformer.numeric_],
    }


def write_variant(output, partitions, predictors, missing_limit):
    split_dir = output / "split"
    transformed_dir = output / "transformed"
    split_dir.mkdir(parents=True)
    transformed_dir.mkdir()
    train = partitions["train"]
    transformer = TabularPreprocessor(missing_limit).fit(train[predictors])
    info = feature_metadata(transformer, train)
    write_json(transformed_dir / "feature_metadata.json", info)
    joblib.dump(transformer, transformed_dir / "transformer.joblib")
    for name, rows in partitions.items():
        rows.to_csv(split_dir / f"{name}.csv", index=False)
        transformed_rows(transformer, rows, predictors).to_csv(transformed_dir / f"{name}.csv", index=False)
    return {
        "partitions": {name: describe(rows) for name, rows in partitions.items()},
        "input_predictors": len(predictors),
        "retained_predictors": len(info["kept_predictors"]),
        "transformed_predictors": len(info["output_predictors"]),
        "transformer": f"{output.name}/transformed/transformer.joblib",
        "feature_metadata": f"{output.name}/transformed/feature_metadata.json",
    }


def file_checksums(output):
    return {
        path.relative_to(output).as_posix(): digest(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != output / "manifest.json"
    }


def verify_release(output):
    manifest = read_json(output / "manifest.json")
    prepared = (output / manifest["source_preprocessing"]).resolve()
    frames, inputs, configs = load_inputs(prepared)
    check(inputs == manifest["source_checksums"], "Release source files differ from the manifest")
    actual = file_checksums(output)
    check(actual == manifest["file_checksums"], "Release file inventory or checksum differs")
    assignments = assign_patients(frames, manifest["split"])
    pd.testing.assert_frame_equal(read_csv(output / "split_assignments.csv"), assignments)
    for variant, frame in frames.items():
        partitions = partition_rows(frame, assignments)
        predictors = [name for name in frame if name not in {*IDS, TARGET}]
        train = partitions["train"]
        transformer = TabularPreprocessor(configs[variant]["missing_fraction_limit"]).fit(train[predictors])
        entry = manifest["variants"][variant]
        check(
            entry["partitions"] == {name: describe(rows) for name, rows in partitions.items()},
            "Split counts differ",
        )
        check(
            read_json(output / entry["feature_metadata"]) == feature_metadata(transformer, train),
            f"{variant} fitted metadata differs from a training-only refit",
        )
        for name, rows in partitions.items():
            pd.testing.assert_frame_equal(
                rows,
                read_csv(output / variant / "split" / f"{name}.csv"),
                check_dtype=False,
                check_exact=True,
            )
            pd.testing.assert_frame_equal(
                transformed_rows(transformer, rows, predictors),
                read_csv(output / variant / "transformed" / f"{name}.csv"),
                check_dtype=False,
                rtol=1e-12,
                atol=1e-12,
            )
    return manifest


def release_summary(manifest):
    rows = []
    for variant, entry in manifest["variants"].items():
        for name, counts in entry["partitions"].items():
            rows.append(
                f"| {variant} | {name} | {counts['patients']:,} | {counts['aki_positive']:,} | "
                f"{counts['aki_negative']:,} | {counts['aki_prevalence']:.2%} |"
            )
    split_rows = "\n".join(rows)
    features = "\n".join(
        f"| {variant} | {entry['input_predictors']} | {entry['retained_predictors']} | {entry['transformed_predictors']} |"
        for variant, entry in manifest["variants"].items()
    )
    return f"""# MIMIC-IV 3.1 modeling data · {manifest["release_id"]}

This release uses one 70/15/15 assignment over **{manifest["union_patients"]:,} unique patients** across both variants. It stratifies on AKI label with seed {manifest["split"]["seed"]}. The **{manifest["shared_patients"]:,} shared patients** have the same label and partition in both variants. Rounding and differences in cohort membership slightly change the realized sizes.

| Variant | Split | Patients | AKI | Non-AKI | AKI prevalence |
| --- | --- | ---: | ---: | ---: | ---: |
{split_rows}

| Variant | Input predictors | Retained by training missingness filter | Transformed columns |
| --- | ---: | ---: | ---: |
{features}

## Which files to use

- **`split/`** contains the original feature values and identifiers for each partition. Use these inputs for cross-validation and fit the transformer within each training fold.
- **`transformed/`** contains finite numeric predictors and `aki_label` for each partition. The files keep the row order of the corresponding untouched split. Each transformer was fitted on its own variant's training rows using the advanced feature whitelist. The output includes missingness indicators and one-hot columns.
- **`split_assignments.csv`** records the shared assignment. **`manifest.json`** records source and output checksums, counts, versions, and file locations.

The inherited urine timing limitation from clinical preprocessing still applies. Model fitting and evaluation are separate steps.
"""


def build_release(study, release_id):
    check(
        bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", release_id)), "Use a simple release directory name"
    )
    prepared = study / "preprocessed"
    releases = study / "releases"
    releases.mkdir(exist_ok=True)
    output = releases / release_id
    check(not output.exists() and not output.is_symlink(), "Choose a new release ID")
    frames, inputs, configs = load_inputs(prepared)
    assignments = assign_patients(frames, RELEASE_SPLIT)
    common = frames["original"].subject_id.isin(frames["updated_v1"].subject_id)
    workspace = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=workspace, text=True).strip()
    with TemporaryDirectory(prefix=f".{release_id}-", dir=releases) as tmp:
        staging = Path(tmp)
        assignments.to_csv(staging / "split_assignments.csv", index=False)
        variants = {}
        for variant, frame in frames.items():
            predictors = [name for name in frame if name not in {*IDS, TARGET}]
            variants[variant] = write_variant(
                staging / variant,
                partition_rows(frame, assignments),
                predictors,
                configs[variant]["missing_fraction_limit"],
            )
        manifest = {
            "release_id": release_id,
            "dataset_version": "3.1",
            "feature_schema_version": configs["original"]["feature_schema_version"],
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": revision,
            "release_source_sha256": {
                f"abi_aki/{name}": digest(Path(__file__).with_name(name))
                for name in ("release.py", "modeling.py", "preprocessing.py")
            },
            "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "joblib")},
            "python": platform.python_version(),
            "source_preprocessing": os.path.relpath(
                prepared.resolve(), output.parent.resolve() / output.name
            ),
            "source_checksums": inputs,
            "split": RELEASE_SPLIT,
            "stratify": TARGET,
            "assignment_unit": "subject_id",
            "assignment_file": "split_assignments.csv",
            "union_patients": len(assignments),
            "shared_patients": int(common.sum()),
            "missing_fraction_limit": configs["original"]["missing_fraction_limit"],
            "variants": variants,
            "model_fit": False,
        }
        (staging / "README.md").write_text(release_summary(manifest), encoding="utf-8")
        manifest["file_checksums"] = file_checksums(staging)
        write_json(staging / "manifest.json", manifest)
        verify_release(staging)
        # Reserve the destination only after staging verification succeeds.
        output.mkdir()
        staging.replace(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--study", type=Path, default=Path("data/mimiciv_3_1"))
    build.add_argument("--release-id", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("release", type=Path)
    args = parser.parse_args()
    manifest = (
        build_release(args.study, args.release_id)
        if args.command == "build"
        else verify_release(args.release)
    )
    print(
        json.dumps(
            {
                "release_id": manifest["release_id"],
                "union_patients": manifest["union_patients"],
                "shared_patients": manifest["shared_patients"],
                "variants": manifest["variants"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
