"""Real neural training, isolation, persistence, and pipeline integration."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ddos_iot.rnn import RNNClassifier


@unittest.skipUnless(importlib.util.find_spec("torch"), "install requirements-rnn.txt")
class RNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        (ROOT / "tmp").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "tmp", prefix="rnn_test_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rng = np.random.default_rng(21)
        self.y = np.tile([0, 1], 100)
        self.x = pd.DataFrame({"noise": rng.normal(size=200), "signal": self.y * 4.0 - 2.0})

    def model(self, **kwargs):
        return RNNClassifier(**{"hidden_size": 8, "epochs": 8, "batch_size": 32,
                                "learning_rate": .03, "random_state": 17, **kwargs})

    def test_learns_and_predicts_normalized_class_ordered_probabilities(self):
        model = self.model().fit(self.x, self.y)
        scores = model.predict_proba(self.x)
        self.assertGreater((model.predict(self.x) == self.y).mean(), .95)
        self.assertEqual(scores.shape, (200, 2))
        np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-6)
        self.assertTrue(np.isfinite(scores).all())
        self.assertLess(model.history_[-1]["train_loss"], model.history_[0]["train_loss"])

    def test_scaler_uses_only_inner_training_rows(self):
        model = self.model(epochs=1).fit(self.x, self.y)
        fit, _ = train_test_split(np.arange(200), test_size=.2, stratify=self.y, random_state=17)
        expected = self.x.iloc[fit].to_numpy(dtype=np.float32).mean(axis=0, dtype=np.float64)
        np.testing.assert_allclose(model.scaler_.mean_, expected)

    def test_external_validation_never_updates_scaler_or_encoder(self):
        validation = self.x + 10000
        model = self.model(epochs=1, validation_fraction=0).fit(
            self.x, self.y, sample_weight=np.where(self.y == 1, 3., 1.),
            validation=(validation, self.y), validation_weight=np.ones(200))
        np.testing.assert_allclose(model.scaler_.mean_, self.x.mean())
        self.assertIn("validation_loss", model.history_[0])

    def test_early_stopping_restores_best_weights(self):
        first = self.model(epochs=1).fit(self.x, self.y)
        with patch.object(RNNClassifier, "_loss", side_effect=[1., 2., 3.]):
            stopped = self.model(epochs=10, patience=2).fit(self.x, self.y)
        self.assertEqual((stopped.best_epoch_, stopped.n_iter_), (1, 3))
        np.testing.assert_allclose(stopped.predict_proba(self.x), first.predict_proba(self.x))

    def test_persistence_clone_and_batch_independence(self):
        model = self.model().fit(self.x, np.where(self.y, "attack", "benign"))
        expected = model.predict_proba(self.x)
        np.testing.assert_allclose(model.predict_proba(self.x.iloc[[7]])[0], expected[7], atol=1e-6)
        joblib.dump(model, self.root / "model.joblib")
        loaded = joblib.load(self.root / "model.joblib")
        self.assertNotIn("_network", loaded.__dict__)
        np.testing.assert_array_equal(loaded.predict_proba(self.x), expected)
        np.testing.assert_array_equal(loaded.classes_, ["attack", "benign"])
        with self.assertRaises(NotFittedError):
            clone(model).predict(self.x)
        with self.assertRaises(ValueError):
            model.predict(self.x[["signal", "noise"]])

    def test_invalid_values_weights_and_unavailable_gpu(self):
        for kwargs in ({"epochs": 0}, {"learning_rate": float("nan")}, {"batch_size": -1}):
            with self.assertRaises(ValueError):
                self.model(**kwargs).fit(self.x, self.y)
        with self.assertRaises(ValueError):
            self.model().fit(self.x * np.nan, self.y)
        with self.assertRaises(ValueError):
            self.model().fit(self.x, self.y, sample_weight=np.zeros(200))
        with patch("torch.cuda.is_available", return_value=False), self.assertRaisesRegex(RuntimeError, "CUDA"):
            self.model(device="gpu").fit(self.x, self.y)

    def test_binary_training_and_saved_prediction(self):
        from train import parse_args
        from ddos_iot.modeling import load_model, run_training
        data = self.root / "data"
        data.mkdir()
        self.x.assign(target=self.y).iloc[:160].to_csv(data / "train.csv", index=False)
        self.x.assign(target=self.y).iloc[160:].to_csv(data / "test.csv", index=False)
        with patch.object(sys, "argv", ["train", "--model", "rnn", "--processed-path", str(data),
                                        "--output-path", str(self.root / "binary"), "--rnn-epochs", "3", "--no-plots"]):
            args = parse_args()
        run_training(args)
        bundle = load_model(self.root / "binary/model.joblib")
        self.assertEqual(bundle["model"].predict_proba(self.x.iloc[:3]).shape, (3, 2))
        self.assertTrue((self.root / "binary/training_history.csv").is_file())
        report = json.loads((self.root / "binary/rnn_training.json").read_text())
        self.assertFalse(report["temporal_traffic_model"])

    def test_multiclass_training_bundles_and_streaming_prediction(self):
        from multiclass import parse_args
        from ddos_iot.attack_families import FAMILY_MEMBERS
        from ddos_iot.multiclass import load_multiclass_bundle, run_multiclass_training
        from ddos_iot.multiclass_inference import run_multiclass_prediction
        for count in (8, 34):
            with self.subTest(classes=count):
                labels = ([members[0] for members in FAMILY_MEMBERS.values()] if count == 8
                          else [f"attack_{i:02d}" for i in range(34)])
                frame = pd.DataFrame({"signal": np.repeat(np.arange(count), 15).astype(float),
                                      "label": np.repeat(labels, 15)})
                train_file, test_file = self.root / f"train{count}.csv", self.root / f"test{count}.csv"
                frame.to_csv(train_file, index=False)
                frame.groupby("label").head(3).to_csv(test_file, index=False)
                out = self.root / f"mc{count}"
                args = parse_args(["--num-classes", str(count), "--data-protocol", "existing", "--models", "rnn",
                                   "--train-input-path", str(train_file), "--test-input-path", str(test_file),
                                   "--output-path", str(out), "--feature-selection", "none", "--cv-folds", "0",
                                   "--rnn-epochs", "2", "--rnn-hidden-size", "8", "--no-plots"])
                report = run_multiclass_training(args)
                self.assertFalse(report["failures"])
                self.assertIn("validation_loss", pd.read_csv(out / "rnn/early_stopping_history.csv").columns)
                bundle = load_multiclass_bundle(out / "rnn/model.joblib")
                self.assertEqual(bundle.predict_proba(frame).shape, (len(frame), count))
                result = run_multiclass_prediction(out / "rnn/model.joblib", test_file,
                                                  out / "predictions.csv", chunk_size=7)
                self.assertEqual(result["rows"], count * 3)

    def test_multiclass_rnn_cross_validation_uses_rnn_grid(self):
        from multiclass import parse_args
        from ddos_iot.multiclass import grid_search, resolve_parameter_grids
        args = parse_args(["--num-classes", "8", "--models", "rnn", "--feature-selection", "none",
                           "--cv-preprocessing", "fold", "--rnn-epochs", "1", "--rnn-hidden-size", "4"])
        grid = resolve_parameter_grids(args)["rnn"]
        self.assertEqual(set(grid), {"rnn_epochs", "rnn_learning_rate", "rnn_hidden_size"})
        y = np.repeat(np.arange(8), 15)
        x = pd.DataFrame({"signal": y.astype(float)})
        result = grid_search("rnn", x, y, args, grid, self.root / "cv")
        self.assertEqual(result["status"], "complete")
        self.assertEqual(len(result["best_fold_scores"]), 5)


class OptionalDependencyTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "tmp").mkdir(exist_ok=True)

    def test_missing_torch_reports_optional_install_command(self):
        from ddos_iot.rnn import require_torch
        with patch.dict(sys.modules, {"torch": None}), self.assertRaisesRegex(ImportError, "requirements-rnn.txt"):
            require_torch()

    def test_full_pipeline_forwards_rnn_settings_and_preserves_defaults(self):
        sys.path.insert(0, str(ROOT))
        import run

        with patch.object(sys, "argv", ["run", "--models", "rnn", "--rnn-epochs", "7",
                                        "--rnn-hidden-size", "16", "--rnn-device", "cpu"]):
            args = run.parse_args()
        forwarded = run.build_model_comparison_args(args)
        self.assertEqual((forwarded.models, forwarded.rnn_epochs, forwarded.rnn_hidden_size), (("rnn",), 7, 16))
        with patch.object(sys, "argv", ["run"]):
            self.assertNotIn("rnn", run.parse_args().models)

    def test_dashboard_discovers_rnn_without_loading_it(self):
        from ddos_iot.dashboard_runs import saved_models

        with tempfile.TemporaryDirectory(dir=ROOT / "tmp", prefix="rnn_discovery_") as temp:
            model = Path(temp) / "rnn/model.joblib"
            model.parent.mkdir()
            model.write_bytes(b"discovery must not load models")
            with patch("joblib.load", side_effect=AssertionError("must not deserialize")):
                self.assertEqual(saved_models(Path(temp)), [model])

    def test_binary_dashboard_passes_selected_rnn_settings(self):
        import subprocess
        from streamlit.testing.v1 import AppTest
        from ddos_iot import dashboard

        source = "from ddos_iot.dashboard import render_pipeline_runner\nrender_pipeline_runner()"
        summary = {"train_rows": 100, "test_rows": 40, "feature_count": 2}
        with patch.object(dashboard, "read_processed_split_summary", return_value=summary), \
             patch.object(dashboard, "run_command", return_value=subprocess.CompletedProcess([], 1, "", "test")) as launch:
            app = AppTest.from_string(source, default_timeout=30).run()
            next(m for m in app.multiselect if m.label == "Models").set_value(["rnn"]).run()
            next(n for n in app.number_input if n.label == "Maximum RNN epochs").set_value(7).run()
            next(b for b in app.button if b.label == "Run Training And Comparison").click().run()
            self.assertEqual(len(app.exception), 0)
            command = launch.call_args.args[0]
            self.assertEqual(command[command.index("--models") + 1], "rnn")
            self.assertEqual(command[command.index("--rnn-epochs") + 1], "7")


if __name__ == "__main__":
    unittest.main()
