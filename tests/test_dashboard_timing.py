"""Timing units, task isolation, and report-only rendering stay consistent."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ddos_iot import dashboard, dashboard_journey
from ddos_iot.dashboard_timing import detection_times, inference_timing


class DetectionTimingTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "tmp").mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=ROOT / "tmp", prefix="detection_timing_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.models = self.root / "models"

    def write(self, relative, value):
        path = self.models / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def fixture(self):
        self.write("requested_model_comparison/lightgbm/metrics.json", {"test": {
            "inference_time_seconds": .25, "inference_rows": 100_000, "f1": .99}})
        self.write("binary_rnn_v1/model_metadata.json", {"model": "rnn", "target": "0=Benign, 1=DDoS"})
        self.write("binary_rnn_v1/metrics.json", {"train": {"inference_time_seconds": 999, "inference_rows": 1},
            "test": {"accuracy": .99, "f1": .98, "recall": .97, "inference_time_seconds": .35,
                     "inference_rows": 100_000, "classification_report": {"macro avg": {"f1-score": .96}}}})
        self.write("binary_rnn_v1/rnn_training.json", {"prediction_device": "cpu"})
        for count, folder in ((8, "multiclass_8_tuned"), (34, "multiclass_34")):
            self.write(f"{folder}/xgboost/metrics.json", {
                "model": "xgboost", "class_count": count, "inference_seconds": .2,
                "test_rows": 50_000, "inference_device": "cpu"})
            self.write(f"{count}class_rnn_v1/rnn/metrics.json", {
                "model": "rnn", "class_count": count, "inference_seconds": .6, "test_rows": 100_000,
                "inference_device": "cpu", "accuracy": .98, "macro_f1": .63})

    def test_milliseconds_microseconds_and_batch_totals_use_consistent_units(self):
        self.assertEqual(inference_timing({"inference_time_per_row_ms": .0035}, binary=True)["Detection (µs/row)"], 3.5)
        self.assertEqual(inference_timing({"inference_us_per_sample": 3.5})["Detection (µs/row)"], 3.5)
        timed = inference_timing({"inference_time_seconds": .35, "inference_rows": 100_000,
                                  "inference_time_per_row_ms": 99}, binary=True)
        self.assertEqual(timed, {"Detection (µs/row)": 3.5, "Batch inference (s)": .35, "Evaluated rows": 100_000})
        self.assertIsNone(inference_timing({"inference_us_per_sample": 2})["Batch inference (s)"])

    def test_invalid_missing_and_training_only_timings_are_not_presented_as_fast_models(self):
        for value in (None, 0, -1, True, float("nan"), float("inf"), "0.5"):
            self.assertIsNone(inference_timing({"inference_seconds": value, "test_rows": 100,
                                                "inference_us_per_sample": value})["Detection (µs/row)"])
        self.write("requested_model_comparison/xgboost/metrics.json", {
            "train": {"inference_time_seconds": .001, "inference_rows": 100}})
        self.assertTrue(detection_times(self.models, "Binary").empty)

    def test_models_are_compared_within_task_and_keep_counts_devices_and_runs(self):
        self.fixture()
        binary = detection_times(self.models, "Binary")
        self.assertEqual(binary.Model.tolist(), ["LightGBM", "RNN"])
        self.assertEqual(binary["Detection (µs/row)"].tolist(), [2.5, 3.5])
        self.assertEqual(binary.Device.tolist(), ["Not recorded", "cpu"])
        self.assertEqual(binary.Run.tolist(), ["requested_model_comparison", "binary_rnn_v1"])
        for count in (8, 34):
            run = self.models / f"{count}class_rnn_v1"
            frame = detection_times(self.models, f"{count}-class", run=run)
            self.assertEqual(frame.Model.tolist(), ["XGBoost", "RNN"])
            self.assertEqual(frame["Detection (µs/row)"].tolist(), [4, 6])
            self.assertEqual(frame["Evaluated rows"].tolist(), [50_000, 100_000])
            self.assertEqual(len(frame), 2, "The selected RNN run must not be duplicated")

    def test_frontend_shows_rnn_and_all_task_comparisons_without_weights(self):
        from streamlit.testing.v1 import AppTest

        self.fixture()
        with patch.object(dashboard_journey, "PROJECT_ROOT", self.root), \
             patch.object(dashboard, "MODEL_COMPARISON_DIR", self.models / "requested_model_comparison"), \
             patch("joblib.load", side_effect=AssertionError("Do not load models")), \
             patch("pandas.read_csv", side_effect=AssertionError("Do not read datasets")), \
             patch.object(dashboard, "run_command", side_effect=AssertionError("Do not benchmark or train")), \
             patch.dict(sys.modules, {"torch": None}):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
            tables = [item.value for item in app.dataframe if "Model" in item.value and "Detection (µs/row)" in item.value]
            self.assertEqual(len(tables), 3)
            self.assertTrue(all("RNN" in table.Model.tolist() for table in tables))
            self.assertTrue(any("different row counts" in item.value for item in app.info))
            app.radio(key="dashboard_navigation").set_value("Workflows").run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(next(item.value for item in app.metric if item.label == "RNN detection time"), "3.500 µs/row")
            app.radio(key="binary_page").set_value("Model Comparison").run()
            self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
            self.assertTrue(any(item.value == "Binary detection time comparison" for item in app.subheader))


if __name__ == "__main__":
    unittest.main()
