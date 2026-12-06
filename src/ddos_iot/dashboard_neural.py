"""Display completed neural experiments from small reports, without loading models."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from ddos_iot.dashboard_timing import inference_timing


TRANSFER_REPORT = "outputs/transfer/cyberroberta_8class_pilot_v2/report.json"
TRANSFER_LABELS = {
    "scratch": "Random transformer",
    "frozen": "Frozen CyberRoBERTa",
    "finetune": "Fine-tuned CyberRoBERTa",
    "tabular_baseline": "Gradient boosting",
}


def read_small_report(path: Path) -> dict:
    try:
        if path.stat().st_size > 2_000_000:
            return {}
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _score(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def read_macro_scores(path: Path) -> dict:
    """Read macro averages from the saved, small classification report."""
    try:
        if path.stat().st_size > 2_000_000:
            return {}
        with path.open(encoding="utf-8", newline="") as handle:
            macro = next((row for row in csv.DictReader(handle) if row.get("class") == "macro avg"), {})
        return {name: float(macro[name]) for name in ("precision", "recall") if macro.get(name)}
    except (OSError, ValueError, csv.Error):
        return {}


def rnn_results(root: Path) -> pd.DataFrame:
    rows = []
    for task, folder, relative in (
        ("Binary", "binary_rnn_v1", "metrics.json"),
        ("8-class", "8class_rnn_v1", "rnn/metrics.json"),
        ("34-class", "34class_rnn_v1", "rnn/metrics.json"),
    ):
        report = read_small_report(root / "models" / folder / relative)
        if task == "Binary":
            test = report.get("test", {})
            if not isinstance(test, dict):
                continue
            classification = test.get("classification_report", {})
            macro = classification.get("macro avg", {}) if isinstance(classification, dict) else {}
            macro = macro if isinstance(macro, dict) else {}
            macro_f1 = macro.get("f1-score")
            accuracy, test_rows = test.get("accuracy"), test.get("inference_rows")
            timing = inference_timing(test, binary=True)
        else:
            if report.get("class_count") != int(task.split("-")[0]) or report.get("model") != "rnn":
                continue
            macro_f1, accuracy, test_rows = report.get("macro_f1"), report.get("accuracy"), report.get("test_rows")
            macro = read_macro_scores(root / "models" / folder / "rnn/classification_report_test.csv")
            timing = inference_timing(report)
        if not (_score(macro_f1) and _score(accuracy)):
            continue
        rows.append({"Task": task, "Accuracy": accuracy,
                     "Macro-Precision": macro.get("precision") if _score(macro.get("precision")) else None,
                     "Macro-Recall": macro.get("recall") if _score(macro.get("recall")) else None,
                     "Macro-F1": macro_f1,
                     **timing, "Evaluated rows": test_rows if type(test_rows) is int and test_rows > 0 else None})
    return pd.DataFrame(rows, columns=["Task", "Accuracy", "Macro-Precision", "Macro-Recall", "Macro-F1", "Detection (µs/row)",
                                       "Batch inference (s)", "Evaluated rows"])


def transfer_results(root: Path) -> tuple[dict, pd.DataFrame]:
    report = read_small_report(root / TRANSFER_REPORT)
    comparison = report.get("comparison", [])
    rows = []
    if isinstance(comparison, list):
        for mode, label in TRANSFER_LABELS.items():
            matches = [row for row in comparison if isinstance(row, dict) and row.get("mode") == mode]
            if len(matches) != 1:
                continue
            row = matches[0]
            if not all(_score(row.get(key)) for key in
                       ("validation_macro_f1", "macro_f1", "accuracy", "benign_false_positive_rate")):
                continue
            rows.append({"Approach": label, "Validation Macro-F1": row["validation_macro_f1"],
                         "Holdout Macro-F1": row["macro_f1"], "Holdout accuracy": row["accuracy"],
                         "Benign false-positive rate": row["benign_false_positive_rate"]})
    return report, pd.DataFrame(rows)


def render_binary_rnn_summary(models_root: Path) -> None:
    """Keep the binary RNN visible in its own workflow, even without weights."""
    folder = models_root / "binary_rnn_v1"
    test = read_small_report(folder / "metrics.json").get("test")
    if not isinstance(test, dict) or not _score(test.get("accuracy")):
        return
    classification = test.get("classification_report", {})
    macro = classification.get("macro avg", {}) if isinstance(classification, dict) else {}
    macro_f1 = macro.get("f1-score") if isinstance(macro, dict) else None
    with st.container(border=True, key="panel_binary_rnn_results"):
        st.subheader("RNN · Binary results")
        st.write("Completed Benign vs DDoS training and evaluation.")
        values = (("RNN accuracy", test.get("accuracy")), ("RNN DDoS F1", test.get("f1")),
                  ("RNN Macro-F1", macro_f1), ("RNN attack recall", test.get("recall")))
        for column, (label, value) in zip(st.columns(4), values):
            column.metric(label, f"{value:.2%}" if _score(value) else "Unavailable")
        timing = inference_timing(test, binary=True)
        if timing["Detection (µs/row)"] is not None:
            latency, batch = st.columns(2)
            latency.metric("RNN detection time", f"{timing['Detection (µs/row)']:.3f} µs/row")
            seconds = timing["Batch inference (s)"]
            batch.metric("RNN batch inference", f"{seconds:.3f} s" if seconds is not None else "Unavailable")
            st.caption("Detection time is the recorded average per row during batch inference, excluding training.")
        rows = test.get("inference_rows")
        if type(rows) is int and rows > 0:
            st.caption(f"Saved RNN test evaluation · {rows:,} traffic rows. "
                       "DDoS F1 measures attack detection; Macro-F1 gives both classes equal weight.")
        st.caption("To train: Run Pipeline → Models → rnn. For diagnostics: Model Comparison → Model → RNN.")
        if (folder / "model.joblib").is_file():
            st.info("Saved RNN weights are available. Open Predict and choose RNN in the Model selector.")
        else:
            st.info("RNN results are available here. Prediction requires the saved RNN weights, "
                    "which are not included in this deployment.")


def render_neural_experiments(root: Path) -> None:
    rnn = rnn_results(root)
    if not rnn.empty:
        with st.container(border=True, key="panel_rnn_experiments"):
            st.subheader("RNN experiments")
            st.write("Completed training and evaluation for binary detection, attack families, and original labels.")
            for column, row in zip(st.columns(len(rnn)), rnn.to_dict("records")):
                column.metric(f"{row['Task']} RNN Macro-F1", f"{row['Macro-F1']:.2%}")
            display = rnn.copy()
            for name in ("Accuracy", "Macro-Precision", "Macro-Recall", "Macro-F1"):
                display[name] = display[name].map(lambda value: f"{value:.2%}" if _score(value) else "Unavailable")
            st.dataframe(display, hide_index=True, width="stretch", column_config={
                "Detection (µs/row)": st.column_config.NumberColumn(format="%.3f"),
                "Batch inference (s)": st.column_config.NumberColumn(format="%.3f"),
            })
            st.caption("Precision, recall, and F1 are macro averages, giving each class equal weight. "
                       "Saved test results for each task. These runs use different datasets and training settings; "
                       "their scores do not replace the selected models above. The RNN reads features within each row, "
                       "rather than traffic over time.")
            st.info("Open Workflows → Run Pipeline to train an RNN. For saved predictions, choose your task → Predict. "
                    "Prediction requires the saved model weights on this computer.")

        from ddos_iot.dashboard_timing import render_detection_comparison

        for task in ("Binary", "8-class", "34-class"):
            render_detection_comparison(root / "models", task)

    report, transfer = transfer_results(root)
    if not transfer.empty:
        with st.container(border=True, key="panel_transfer_experiment"):
            st.subheader("Transfer learning · CyberRoBERTa")
            st.write("8-class pilot comparing random initialization, a frozen pretrained encoder, "
                     "full fine-tuning, and gradient boosting on the same small partitions.")
            chart = (alt.Chart(transfer).mark_bar(cornerRadiusEnd=4, color="#0f766e").encode(
                x=alt.X("Holdout Macro-F1:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
                y=alt.Y("Approach:N", sort=transfer.Approach.tolist(), title=None),
                tooltip=["Approach:N", alt.Tooltip("Holdout Macro-F1:Q", format=".2%")],
            ).properties(height=200).configure_view(stroke=None))
            st.altair_chart(chart, width="stretch")
            display = transfer.copy()
            for name in display.columns.drop("Approach"):
                display[name] = display[name].map(lambda value: f"{value:.2%}")
            st.dataframe(display, hide_index=True, width="stretch")
            protocol = report.get("protocol", {})
            counts = protocol.get("rows", {}) if isinstance(protocol, dict) else {}
            if isinstance(counts, dict) and all(type(counts.get(key)) is int and counts[key] > 0
                                              for key in ("train", "validation", "holdout")):
                st.caption(f"{counts['train']:,} training · {counts['validation']:,} validation · "
                           f"{counts['holdout']:,} holdout rows, balanced across eight classes.")
            st.caption("Pilot holdout sampled from the training CSV; the official test set was untouched. "
                       "This CSV adaptation uses a different feature representation from the original paper. "
                       "External pretraining overlap is unknown.")
            neural = transfer.loc[transfer.Approach != "Gradient boosting"]
            if len(neural) == 3 and neural["Benign false-positive rate"].eq(1).all():
                st.warning("All three neural approaches misclassified every Benign holdout example. "
                           "Keep the established models for predictions; this transfer experiment needs more work.")
            path = root / "docs/CYBERROBERTA_TRANSFER_RESULTS.md"
            if path.is_file() and path.stat().st_size <= 2_000_000:
                st.download_button("Download transfer-learning results", path.read_text(encoding="utf-8"),
                                   file_name=path.name, mime="text/markdown", key="transfer_results_download")
