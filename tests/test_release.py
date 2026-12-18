import pandas as pd
import pytest

from abi_aki.data_audit import write_json
from abi_aki.exports import IDS, digest
from abi_aki.features import feature_groups
from abi_aki.release import (
    RELEASE_SPLIT,
    TARGET,
    VARIANTS,
    assign_patients,
    build_release,
    read_csv,
    read_json,
    verify_release,
)


def synthetic_variants():
    columns = feature_groups()["advanced"]
    predictors = pd.DataFrame(float("nan"), index=range(60), columns=columns)
    predictors["age"] = range(35, 95)
    predictors["gender"] = "F"
    keys = pd.DataFrame({key: range(offset, offset + 60) for key, offset in zip(IDS, (100, 200, 300))})
    frame = pd.concat([keys, predictors], axis=1).assign(aki_label=[0, 1] * 30)
    return {"original": frame.iloc[:-2].copy(), "updated_v1": frame.iloc[2:].copy()}


def save_inputs(study, frames):
    for variant, frame in frames.items():
        out = study / "preprocessed" / variant
        out.mkdir(parents=True)
        source = out / "preprocessed_data.csv"
        frame.to_csv(source, index=False)
        write_json(out / "metadata/feature_groups.json", feature_groups())
        write_json(
            out / "metadata/config.json",
            {
                "variant": variant,
                "dataset_version": "3.1",
                "feature_schema_version": 5,
                "missing_fraction_limit": 0.2,
            },
        )
        write_json(
            out / "metadata/status.json",
            {"status": "prepared_with_timing_caveat", "final_sha256": digest(source)},
        )


def test_release_assignments_and_holdout_isolation(tmp_path):
    frames = synthetic_variants()
    assignments = assign_patients(frames, RELEASE_SPLIT)
    holdout = assignments.loc[assignments.split.ne("train"), "subject_id"]
    for frame in frames.values():
        mask = frame.subject_id.isin(holdout)
        frame.loc[mask, "age"] = 999
        frame.loc[mask, "gender"] = "holdout-only"
        frame.loc[mask, "creatinine_mean"] = 50
    save_inputs(tmp_path, frames)
    result = build_release(tmp_path, "v1")
    release = tmp_path / "releases/v1"
    assert result == verify_release(release)
    assert result["union_patients"] == 60 and result["shared_patients"] == 56
    pd.testing.assert_frame_equal(assignments, read_csv(release / "split_assignments.csv"))
    for variant in VARIANTS:
        entry = result["variants"][variant]
        metadata = read_json(release / entry["feature_metadata"])
        output = read_csv(release / variant / "transformed/test.csv")
        assert set(IDS).isdisjoint(output.columns)
        assert list(output) == [*metadata["output_predictors"], TARGET]
        assert metadata["numeric_upper"]["age"] < 100
        assert metadata["category_vocabulary"]["gender"] == ["F"]
        assert not output["gender_F"].any()
        assert "creatinine_mean" not in metadata["kept_predictors"]


def test_conflicting_label_aborts_assignment():
    frames = synthetic_variants()
    frames["updated_v1"].loc[2, TARGET] = 1
    with pytest.raises(ValueError, match="disagree on a shared patient"):
        assign_patients(frames, RELEASE_SPLIT)


def test_cv_folds_are_disjoint_and_fit_only_training_rows(tmp_path):
    from abi_aki.cv_folds import build_folds, validation_folds

    frames = synthetic_variants()
    # A unique category and numeric extreme expose leakage from the validation fold.
    frame = frames["updated_v1"]
    assignments = assign_patients(frames, RELEASE_SPLIT)
    dev = set(assignments.loc[assignments.split.ne("test"), "subject_id"]) & set(frame.subject_id)
    special = min(dev)
    frame.loc[frame.subject_id.eq(special), ["gender", "age"]] = ["validation-only", 999]
    save_inputs(tmp_path, frames)
    build_release(tmp_path, "v1")
    release = tmp_path / "releases/v1"
    # Fold construction must work without reading the test CSV.
    (release / "updated_v1/split/test.csv").rename(tmp_path / "held_out.csv")
    output = build_folds(release)
    mapping = read_csv(output / "fold_assignments.csv")
    assert mapping.subject_id.is_unique and set(mapping.subject_id) == dev
    ordered = frame[frame.subject_id.isin(dev)].sort_values("subject_id")
    assert mapping.validation_fold.tolist() == validation_folds(ordered).tolist()
    counts = []
    for i in range(1, 6):
        folder = output / f"fold_{i}"
        train = read_csv(folder / "split/train.csv")
        val = read_csv(folder / "split/validation.csv")
        expected = set(mapping.loc[mapping.validation_fold.eq(i), "subject_id"])
        assert set(val.subject_id) == expected
        assert set(train.subject_id) == dev - expected
        counts.append(int(val[TARGET].sum()))
        ready = folder / "split+transformed"
        info = read_json(ready / "feature_metadata.json")
        assert info["fit_rows"] == len(train)
        assert ("validation-only" in info["category_vocabulary"]["gender"]) == (special not in expected)
        if special in expected:
            assert info["numeric_upper"]["age"] < 100
        for name in ("train", "validation"):
            assert list(read_csv(ready / f"{name}.csv")) == [*info["output_predictors"], TARGET]
    assert max(counts) - min(counts) <= 1
    with pytest.raises(ValueError, match="already exists"):
        build_folds(release)
    with pytest.raises(ValueError, match="checksum mismatch"):
        path = release / "updated_v1/split/train.csv"
        path.write_bytes(path.read_bytes() + b"\n")
        build_folds(release, output=tmp_path / "different")
