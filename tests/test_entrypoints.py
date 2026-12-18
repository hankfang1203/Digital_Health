"""Regression tests for the reusable preprocessing / saved-model interfaces."""

import json
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import train_inference
from abi_aki.config import load_config
from abi_aki.modeling import infer
from abi_aki.modeling import BalancedXGBoost
from abi_aki.preprocessing import TabularPreprocessor


class InterfaceTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("shap") and importlib.util.find_spec("xgboost"), "optional SHAP/XGBoost dependencies")
    def test_native_xgboost_shap_additivity(self):
        from abi_aki.analysis import model_shap_values
        from xgboost import DMatrix
        X = np.asarray([[i, i % 3] for i in range(20)], dtype=float)
        model = BalancedXGBoost(n_estimators=5).fit(X, np.asarray([0] * 10 + [1] * 10))
        explanation = model_shap_values(model, X[:3], X[3:8], ["age", "other"])
        margin = model.model_.get_booster().predict(DMatrix(X[:3]), output_margin=True)
        np.testing.assert_allclose(explanation.values.sum(axis=1) + explanation.base_values, margin, atol=1e-6)

    def test_model_destination_collision_preserves_artifact(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "data"; data.mkdir()
            (data / "features.csv").write_text("stay_id\n1\n")
            (data / "config.json").write_text(json.dumps(load_config()))
            output = Path(temp) / "run"
            target = output / "predictions.csv"
            def fake_train(*args):
                output.mkdir()
                target.write_text("preserve this prediction CSV")
            with patch.object(train_inference, "train", side_effect=fake_train):
                with self.assertRaises(FileExistsError):
                    train_inference.main(["--data-dir", str(data), "--output-dir", str(output), "--model-output", str(target)])
            self.assertEqual(target.read_text(), "preserve this prediction CSV")

    def test_training_entrypoint_reads_config_from_metadata(self):
        from abi_aki.data_audit import write_json
        from abi_aki.readiness import TrainingDataError

        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "prepared"
            config = load_config()
            config["dataset_version"] = "3.1"
            write_json(data / "metadata" / "config.json", config)
            (data / "features.csv").write_text("stay_id\n1\n")
            with patch.object(train_inference, "train", side_effect=TrainingDataError("Synthetic stop")) as train:
                with self.assertRaises(SystemExit) as stop:
                    train_inference.main(["--data-dir", str(data), "--output-dir", str(Path(temp) / "run")])
            self.assertEqual(stop.exception.code, 2)
            self.assertEqual(train.call_args.args[2]["dataset_version"], "3.1")

    def test_missing_saved_model_never_trains(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "data"; data.mkdir()
            (data / "features.csv").write_text("stay_id\n1\n")
            with patch.object(train_inference, "train") as training:
                with self.assertRaises(FileNotFoundError):
                    train_inference.main(["--data-dir", str(data), "--output-dir", str(Path(temp) / "run"),
                                          "--trained-model", str(Path(temp) / "absent.joblib")])
                training.assert_not_called()

    def test_saved_model_without_labels_and_ineligible_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); data = root / "data"; data.mkdir()
            X = pd.DataFrame({"age": [25., 35., 45., 55., 65., 75.]})
            pipeline = Pipeline([("preprocess", TabularPreprocessor()), ("model", LogisticRegression())])
            pipeline.fit(X, [0, 0, 0, 1, 1, 1])
            bundle = {"pipeline": pipeline, "features": ["age"], "threshold": .5, "config": load_config(), "experiment": "baseline__lr", "feature_set": "baseline"}
            model = root / "model.joblib"; joblib.dump(bundle, model)
            original_model = model.read_bytes()
            frame = pd.DataFrame({"subject_id": [1, 2, 3], "stay_id": [11, 12, 13], "age": [30., 60., 70.],
                "prediction_time": ["2150-01-02T00:00:00"] * 3, "observation_hours": [24] * 3,
                "outcome_end_hours": [168] * 3, "feature_schema_version": [5] * 3,
                "eligibility_status": ["eligible", "preexisting_aki", "unknown_baseline"]})
            frame.to_csv(data / "features.csv", index=False)
            with patch.object(train_inference, "train") as training:
                train_inference.main(["--data-dir", str(data), "--output-dir", str(root / "inference"), "--trained-model", str(model)])
                training.assert_not_called()
            output = pd.read_csv(root / "inference/inference.csv")
            # unknown_baseline is scored but flagged; known early AKI is never scored.
            self.assertEqual(output.probability_aki.notna().tolist(), [True, False, True])
            self.assertEqual(output.predicted_aki.notna().tolist(), [True, False, True])
            self.assertEqual(output.baseline_confirmed_at_prediction.tolist(), [True, False, False])
            self.assertEqual(original_model, model.read_bytes())
            self.assertFalse(json.loads((root / "inference/execution.json").read_text())["training_executed"])
            with self.assertRaises(ValueError):
                infer(model, data / "features.csv", root / "wrong_set.csv", feature_set="advanced")
            frame["observation_hours"] = 6
            frame.to_csv(data / "features.csv", index=False)
            with self.assertRaises(ValueError):
                infer(model, data / "features.csv", root / "wrong_window.csv")


class DataRootTests(unittest.TestCase):
    def test_cli_argument_beats_environment_beats_config(self):
        from abi_aki.config import DATA_ROOT_ENV, resolve_data_root
        with tempfile.TemporaryDirectory() as temp:
            cli, env = Path(temp) / "cli", Path(temp) / "env"
            with patch.dict("os.environ", {DATA_ROOT_ENV: str(env)}):
                self.assertEqual(resolve_data_root(load_config(), str(cli))["data_root"], str(cli.resolve()))
                self.assertEqual(resolve_data_root(load_config())["data_root"], str(env.resolve()))
            with patch.dict("os.environ", {}, clear=True):
                config = load_config()
                expected = str(Path(config["data_root"]).resolve())
                self.assertEqual(resolve_data_root(config)["data_root"], expected)

    def test_wrong_data_root_stops_before_writing_outputs(self):
        import preprocess
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "out"
            with self.assertRaises(SystemExit) as stop:
                preprocess.main(["--data-root", str(Path(temp) / "nowhere"), "--output-dir", str(output)])
            self.assertIn("--data-root", str(stop.exception))
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
