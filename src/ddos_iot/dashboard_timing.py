"""Compare recorded inference timings without loading weights or running benchmarks."""

from __future__ import annotations

import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from ddos_iot.dashboard_runs import read_report


MODEL_LABELS = {"rnn": "RNN", "random_forest": "Random forest", "xgboost": "XGBoost",
                "lightgbm": "LightGBM", "catboost": "CatBoost", "naive_bayes": "Naive Bayes",
                "hist_gradient_boosting": "Histogram gradient boosting"}
TIMING_COLUMNS = ["Model", "Detection (µs/row)", "Batch inference (s)", "Evaluated rows", "Device", "Run"]


def _positive(value) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def inference_timing(metrics: dict, *, binary: bool = False) -> dict:
    seconds = metrics.get("inference_time_seconds" if binary else "inference_seconds")
    count = metrics.get("inference_rows" if binary else "test_rows")
    seconds = seconds if _positive(seconds) else None
    count = count if type(count) is int and count > 0 else None
    per_row = metrics.get("inference_time_per_row_ms" if binary else "inference_us_per_sample")
    if seconds is not None and count is not None:
        average = seconds * 1_000_000 / count
    elif _positive(per_row):
        average = per_row * 1_000 if binary else per_row
    else:
        average = None
    return {"Detection (µs/row)": average if _positive(average) else None,
            "Batch inference (s)": seconds, "Evaluated rows": count}


def detection_times(models_root: Path, task: str, *, comparison_dir: Path | None = None,
                    run: Path | None = None) -> pd.DataFrame:
    """Keep tasks and source runs separate; normalize milliseconds to microseconds."""
    binary = task == "Binary"
    folders = []
    if binary:
        comparison = comparison_dir if comparison_dir is not None else models_root / "requested_model_comparison"
        if comparison.is_dir():
            folders.extend(path for path in sorted(comparison.iterdir()) if path.is_dir())
        if models_root.is_dir():
            for path in sorted(models_root.iterdir()):
                if path.is_dir() and read_report(path / "model_metadata.json").get("target") == "0=Benign, 1=DDoS":
                    folders.append(path)
    elif task in ("8-class", "34-class"):
        count = int(task.split("-")[0])
        reference = "multiclass_8_tuned" if count == 8 else "multiclass_34"
        for parent in dict.fromkeys([models_root / reference, models_root / f"{count}class_rnn_v1", run]):
            if parent is not None and parent.is_dir():
                folders.extend(parent / name for name in MODEL_LABELS if (parent / name).is_dir())
    else:
        raise ValueError("Choose Binary, 8-class, or 34-class timings.")
    rows = []
    for folder in dict.fromkeys(folders):
        report = read_report(folder / "metrics.json")
        metrics = report.get("test", {}) if binary else report
        if not isinstance(metrics, dict):
            continue
        if not binary and metrics.get("class_count", count) != count:
            continue
        timing = inference_timing(metrics, binary=binary)
        if timing["Detection (µs/row)"] is None:
            continue
        metadata = read_report(folder / "model_metadata.json")
        name = metadata.get("model") or metrics.get("model") or folder.name
        device = metrics.get("inference_device")
        if not device and name == "rnn":
            device = read_report(folder / "rnn_training.json").get("prediction_device")
        source_run = folder.parent.name if not binary or folder.parent.name == "requested_model_comparison" else folder.name
        rows.append({"Model": MODEL_LABELS.get(name, name), **timing,
                     "Device": device if isinstance(device, str) and device else "Not recorded", "Run": source_run})
    return pd.DataFrame(rows, columns=TIMING_COLUMNS)


def render_detection_comparison(models_root: Path, task: str, *, comparison_dir: Path | None = None,
                                run: Path | None = None) -> None:
    frame = detection_times(models_root, task, comparison_dir=comparison_dir, run=run)
    if frame.empty:
        return
    with st.container(border=True, key=f"panel_detection_{task}"):
        st.subheader(f"{task} detection time comparison")
        st.caption("Average batch inference time per traffic row · lower is faster · 1,000 µs = 1 ms.")
        # Duplicate model families can occur when the selected experiment is an additional run.
        values = frame.sort_values("Detection (µs/row)", kind="stable").copy()
        values["Label"] = values["Model"]
        duplicates = values["Model"].duplicated(keep=False)
        values.loc[duplicates, "Label"] += " · " + values.loc[duplicates, "Run"]
        chart = alt.Chart(values).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("Detection (µs/row):Q", title="Average inference (µs/row)", scale=alt.Scale(zero=True)),
            y=alt.Y("Label:N", sort=values.Label.tolist(), title=None, axis=alt.Axis(labelLimit=230)),
            color=alt.condition(alt.datum.Model == "RNN", alt.value("#0f766e"), alt.value("#94a3b8")),
            tooltip=["Model:N", alt.Tooltip("Detection (µs/row):Q", format=".3f"),
                     alt.Tooltip("Batch inference (s):Q", format=".3f"), "Evaluated rows:Q", "Device:N", "Run:N"],
        ).properties(height=max(130, len(values) * 32)).configure_view(stroke=None)
        st.altair_chart(chart, width="stretch")
        st.dataframe(values[TIMING_COLUMNS], hide_index=True, width="stretch", column_config={
            "Detection (µs/row)": st.column_config.NumberColumn(format="%.3f"),
            "Batch inference (s)": st.column_config.NumberColumn(format="%.3f"),
            "Evaluated rows": st.column_config.NumberColumn(format="%d"),
        })
        st.caption("Recorded evaluations from separate runs; hardware, batch sizes, thread counts, and training "
                   "settings may differ. These averages are not single-request latency or end-to-end network detection time. "
                   "Use a shared benchmark before claiming a model is intrinsically faster.")
        if frame["Evaluated rows"].dropna().nunique() > 1:
            st.info("These runs evaluated different row counts or test splits. Compare per-row averages cautiously; "
                    "total batch times are not directly comparable.")
