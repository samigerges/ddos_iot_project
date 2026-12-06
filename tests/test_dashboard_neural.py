"""Saved neural results remain visible without datasets or optional model runtimes."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ddos_iot import dashboard, dashboard_journey
from ddos_iot.dashboard_neural import TRANSFER_REPORT, rnn_results, transfer_results


class NeuralDashboardTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "tmp").mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=ROOT / "tmp", prefix="neural_dashboard_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def reports(self):
        self.write("models/binary_rnn_v1/metrics.json", {"test": {"accuracy": .99, "inference_rows": 100,
            "classification_report": {"macro avg": {"f1-score": .97}}}})
        for count, score in ((8, .63), (34, .61)):
            self.write(f"models/{count}class_rnn_v1/rnn/metrics.json", {
                "class_count": count, "model": "rnn", "macro_f1": score, "accuracy": .98, "test_rows": 200})
        self.write(TRANSFER_REPORT, {"protocol": {"rows": {"train": 512, "validation": 256, "holdout": 512}},
            "comparison": [{"mode": mode, "macro_f1": score, "validation_macro_f1": score + .01,
                            "accuracy": score + .02, "benign_false_positive_rate": fpr}
                           for mode, score, fpr in (("scratch", .1, 1), ("frozen", .15, 1),
                                                    ("finetune", .29, 1), ("tabular_baseline", .81, .2))]})

    def test_overview_shows_reports_without_loading_weights_or_datasets_and_refreshes(self):
        from streamlit.testing.v1 import AppTest

        self.reports()
        with patch.object(dashboard_journey, "PROJECT_ROOT", self.root), \
             patch("joblib.load", side_effect=AssertionError("Do not load weights")), \
             patch("pandas.read_csv", side_effect=AssertionError("Do not read datasets")), \
             patch.object(dashboard, "run_command", side_effect=AssertionError("Do not train")), \
             patch.dict(sys.modules, {"torch": None, "transformers": None}):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
            metrics = {item.label: item.value for item in app.metric}
            self.assertEqual(metrics["Binary RNN Macro-F1"], "97.00%")
            self.assertEqual(metrics["8-class RNN Macro-F1"], "63.00%")
            self.assertEqual(metrics["34-class RNN Macro-F1"], "61.00%")
            table = next(item.value for item in app.dataframe if "Approach" in item.value)
            self.assertEqual(table["Holdout Macro-F1"].tolist(), ["10.00%", "15.00%", "29.00%", "81.00%"])
            self.assertTrue(any("official test set was untouched" in item.value for item in app.caption))
            self.assertTrue(any("every Benign" in item.value for item in app.warning))
            self.write("models/8class_rnn_v1/rnn/metrics.json", {
                "class_count": 8, "model": "rnn", "macro_f1": .65, "accuracy": .98, "test_rows": 200})
            app.button(key="journey_refresh").click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(next(item.value for item in app.metric if item.label == "8-class RNN Macro-F1"), "65.00%")

    def test_missing_malformed_and_wrong_task_reports_do_not_publish_scores(self):
        self.assertTrue(rnn_results(self.root).empty)
        self.assertTrue(transfer_results(self.root)[1].empty)
        self.write("models/binary_rnn_v1/metrics.json", {"test": {"accuracy": True, "classification_report": []}})
        path = self.write("models/8class_rnn_v1/rnn/metrics.json", {})
        path.write_text("incomplete json", encoding="utf-8")
        self.write("models/34class_rnn_v1/rnn/metrics.json", {
            "class_count": 8, "model": "rnn", "macro_f1": .9, "accuracy": .9})
        self.write(TRANSFER_REPORT, {"comparison": [{"mode": "finetune", "macro_f1": float("nan")}]})
        self.assertTrue(rnn_results(self.root).empty)
        self.assertTrue(transfer_results(self.root)[1].empty)

    def test_binary_prediction_discovers_standalone_rnn_without_multiclass_or_unpickling(self):
        from streamlit.testing.v1 import AppTest

        comparison = self.root / "models/requested_model_comparison"
        legacy = comparison / "lightgbm/model.joblib"
        legacy.parent.mkdir(parents=True)
        legacy.write_bytes(b"Not a pickle")
        rnn = self.root / "models/binary_rnn_v1/model.joblib"
        self.write("models/binary_rnn_v1/model_metadata.json", {"model": "rnn", "target": "0=Benign, 1=DDoS"})
        rnn.write_bytes(b"Not a pickle")
        self.write("models/not_binary/model_metadata.json", {"class_count": 8, "model": "rnn"})
        (self.root / "models/not_binary/model.joblib").write_bytes(b"Not a pickle")
        with patch.object(dashboard, "MODEL_COMPARISON_DIR", comparison), \
             patch("joblib.load", side_effect=AssertionError("Do not load weights")):
            self.assertEqual(dashboard.available_binary_models(), [legacy, rnn])
            app = AppTest.from_string("from ddos_iot.dashboard import render_predict_page\nrender_predict_page()",
                                      default_timeout=30).run()
            self.assertEqual(len(app.exception), 0)
            select = next(item for item in app.selectbox if item.label == "Model")
            self.assertEqual(select.options, ["lightgbm", "RNN · binary_rnn_v1"])
            self.assertEqual(select.value, legacy)
            select.set_value(rnn).run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(select.value, rnn)

    def test_binary_overview_and_comparison_show_rnn_without_weights_or_legacy_comparison(self):
        from streamlit.testing.v1 import AppTest

        self.reports()
        self.write("models/binary_rnn_v1/model_metadata.json", {
            "model": "rnn", "target": "0=Benign, 1=DDoS", "train_rows_used": 250, "feature_count": 2})
        comparison = self.root / "models/requested_model_comparison"
        with patch.object(dashboard, "MODEL_COMPARISON_DIR", comparison), \
             patch.object(dashboard_journey, "PROJECT_ROOT", self.root), \
             patch("joblib.load", side_effect=AssertionError("Do not load weights")), \
             patch.object(dashboard, "run_command", side_effect=AssertionError("Do not train")):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            app.radio(key="dashboard_navigation").set_value("Workflows").run()
            self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
            self.assertTrue(any(item.value == "RNN · Binary results" for item in app.subheader))
            self.assertEqual(next(item.value for item in app.metric if item.label == "RNN Macro-F1"), "97.00%")
            self.assertTrue(any("not included in this deployment" in item.value for item in app.info))
            app.radio(key="binary_page").set_value("Model Comparison").run()
            self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
            self.assertEqual(next(item.value for item in app.metric if item.label == "RNN accuracy"), "99.00%")
            selector = next(item for item in app.selectbox if item.label == "Model")
            self.assertEqual(selector.options, ["RNN · binary_rnn_v1"])


if __name__ == "__main__":
    unittest.main()
