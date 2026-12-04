"""Empty/single-class real-data cohorts must fail before model fitting."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import preprocess
import train_inference
from abi_aki.config import load_config
from abi_aki.data_audit import write_json
from abi_aki.modeling import train
from abi_aki.prepare import prepare
from abi_aki.readiness import TrainingDataError, assess_training_data, require_trainable
from abi_aki.synthetic import make_demo


def cohort(eligible=True, positive_only=False):
    features = pd.DataFrame({"subject_id": range(20), "stay_id": range(20),
                            "eligibility_status": "eligible" if eligible else "preexisting_aki"})
    outcomes = [1] * 20 if positive_only else [0, 1] * 10
    labels = pd.DataFrame({"stay_id": range(20), "aki_label": outcomes,
                           "label_status": ["positive" if value else "negative" for value in outcomes]})
    return features, labels


class ReadinessTests(unittest.TestCase):
    def test_training_baseline_policy(self):
        features, labels = cohort(positive_only=True)
        features["eligibility_status"] = "unknown_baseline"
        labels.loc[1:, "label_status"] = "unknown_baseline"
        labels.loc[1:, "aki_label"] = float("nan")
        original = labels.copy(deep=True)
        usable, report = assess_training_data(features, labels, "landmark")
        self.assertTrue(usable.empty)
        self.assertEqual(report["observed_label_counts_before_eligibility"], {"0": 0, "1": 1})
        with self.assertRaisesRegex(TrainingDataError, "0 confirmed eligible at hour 24"):
            require_trainable(report)
        usable, report = assess_training_data(features, labels, "retrospective")
        self.assertEqual(usable.stay_id.tolist(), [0])
        features.loc[0, "eligibility_status"] = "preexisting_aki"
        self.assertTrue(assess_training_data(features, labels, "retrospective")[0].empty)
        pd.testing.assert_frame_equal(labels, original)

    def test_single_class_and_small_class_are_not_trainable(self):
        _, report = assess_training_data(*cohort(positive_only=True))
        self.assertFalse(report["training_ready"])
        with self.assertRaisesRegex(TrainingDataError, "non-AKI=0: 0"):
            require_trainable(report)
        features, labels = cohort()
        _, report = assess_training_data(features.iloc[:18], labels.iloc[:18])
        self.assertFalse(report["training_ready"])

    def test_valid_cohort_preserves_binary_labels(self):
        usable, report = assess_training_data(*cohort())
        self.assertTrue(report["training_ready"])
        self.assertEqual(usable.aki_label.tolist(), [0, 1] * 10)
        require_trainable(report)

    def test_reject_misaligned_or_corrupt_labels(self):
        features, labels = cohort()
        with self.assertRaisesRegex(ValueError, "stay IDs do not match"):
            assess_training_data(features, labels.iloc[:-1])
        labels.loc[0, "aki_label"] = 0.5
        with self.assertRaisesRegex(ValueError, "Label values must agree"):
            assess_training_data(features, labels)
        labels.loc[0, "aki_label"] = 0
        labels.loc[0, "label_status"] = "censored_before_horizon"
        with self.assertRaisesRegex(ValueError, "other states must remain unlabeled"):
            assess_training_data(features, labels)

    def test_check_data_never_trains_or_modifies_prepared_files(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            features, labels = cohort(eligible=False)
            features.to_csv(path / "features.csv", index=False)
            labels.to_csv(path / "labels.csv", index=False)
            original = {p.name: p.read_bytes() for p in path.iterdir()}
            stream = io.StringIO()
            with patch.object(train_inference, "train") as training, contextlib.redirect_stdout(stream):
                with self.assertRaises(SystemExit) as error:
                    train_inference.main(["--data-dir", str(path), "--check-data"])
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(json.loads(stream.getvalue())["training_ready"])
            training.assert_not_called()
            self.assertEqual(original, {p.name: p.read_bytes() for p in path.iterdir()})

    def test_readiness_prefers_nested_metadata_and_supports_flat_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            features, labels = cohort()
            features["eligibility_status"] = "unknown_baseline"
            features.to_csv(path / "features.csv", index=False)
            labels.to_csv(path / "labels.csv", index=False)
            flat = path / "config.json"
            nested = path / "metadata" / "config.json"
            write_json(flat, {"training_baseline": "landmark"})
            write_json(nested, {"training_baseline": "retrospective"})
            _, report = train_inference.read_training_data(path)
            self.assertEqual(report["supervised_patients"], 20)
            nested.unlink()
            _, report = train_inference.read_training_data(path)
            self.assertEqual(report["supervised_patients"], 0)

    def test_untrainable_fails_before_output_and_model_fit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); data = root / "data"; data.mkdir()
            features, labels = cohort(eligible=False)
            features.to_csv(data / "features.csv", index=False)
            labels.to_csv(data / "labels.csv", index=False)
            write_json(data / "config.json", load_config())
            with patch("abi_aki.modeling.GridSearchCV") as search:
                with self.assertRaises(TrainingDataError):
                    train(data, root / "run", load_config())
            search.assert_not_called()
            self.assertFalse((root / "run").exists())

    def test_preprocessing_and_reuse_report_untrainable_cohort(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); raw = root / "raw"; output = root / "prepared"
            make_demo(raw, n=2)
            config = load_config(); config["data_root"] = str(raw.resolve())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(prepare(config, output))
            self.assertEqual(json.loads((output / "status.json").read_text())["status"], "prepared")
            self.assertFalse(json.loads((output / "training_readiness.json").read_text())["training_ready"])
            original = (output / "features.csv").read_bytes()
            (output / "training_readiness.json").unlink()
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                preprocess.main(["--data-root", str(raw), "--output-dir", str(output)])
            self.assertIn("WARNING", stream.getvalue())
            self.assertTrue((output / "training_readiness.json").exists())
            self.assertEqual(original, (output / "features.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
