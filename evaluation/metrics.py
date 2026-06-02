"""Metric computation and reporting helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.int64)):
        return int(value)
    if isinstance(value, (np.floating, np.float32, np.float64)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def compute_binary_classification_metrics(
    y_true: np.ndarray | pd.Series | list[int],
    y_pred: np.ndarray | pd.Series | list[int],
    y_score: np.ndarray | pd.Series | list[float] | None = None,
) -> dict[str, float | str | dict[str, Any]]:
    """Compute standard binary classification metrics."""

    metrics: dict[str, float | str | dict[str, Any]] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "classification_report": classification_report(
            y_true,
            y_pred,
            zero_division=0,
            output_dict=True,
        ),
    }

    if y_score is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            metrics["roc_auc"] = float("nan")

    return metrics


def classification_summary_to_frame(metrics: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Convert a nested metrics dictionary into a comparison dataframe."""

    rows: list[dict[str, float | str]] = []
    for model_name, model_metrics in metrics.items():
        row: dict[str, float | str] = {"model": model_name}
        row.update(model_metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def save_metrics_json(metrics: dict[str, Any], output_path: str | Path) -> Path:
    """Persist metrics to disk as formatted JSON."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False, default=_json_default)
    return destination


def save_model_comparison_csv(
    comparison_frame: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Persist model comparison metrics to CSV."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    comparison_frame.to_csv(destination, index=False)
    return destination