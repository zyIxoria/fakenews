"""Matplotlib and seaborn chart helpers."""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

from utils.constants import LABEL_TO_NAME

sns.set_theme(style="whitegrid")


def plot_class_distribution(
    frame: pd.DataFrame,
    label_column: str = "label",
    title: str = "Class Distribution",
) -> plt.Figure:
    """Create a bar chart of the target label distribution."""

    if label_column not in frame.columns:
        raise ValueError(f"'{label_column}' column not found in dataframe.")

    counts = frame[label_column].value_counts().sort_index()
    display_labels = [LABEL_TO_NAME.get(int(label), str(label)) for label in counts.index]

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=display_labels, y=counts.values, ax=ax, palette="Blues_r")
    ax.set_title(title)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    for index, value in enumerate(counts.values):
        ax.text(index, value, str(int(value)), ha="center", va="bottom")
    fig.tight_layout()
    return fig


def plot_model_comparison(
    comparison_frame: pd.DataFrame,
    metric: str = "accuracy",
    title: str | None = None,
) -> plt.Figure:
    """Plot a metric comparison across trained models."""

    if "model" not in comparison_frame.columns:
        raise ValueError("Comparison frame must contain a 'model' column.")
    if metric not in comparison_frame.columns:
        raise ValueError(f"Metric '{metric}' not found in comparison frame.")

    plot_title = title or f"Model Comparison - {metric.replace('_', ' ').title()}"

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ordered = comparison_frame.sort_values(metric, ascending=False)
    sns.barplot(data=ordered, x="model", y=metric, ax=ax, palette="viridis")
    ax.set_title(plot_title)
    ax.set_xlabel("Model")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    title: str = "Confusion Matrix",
) -> plt.Figure:
    """Plot a confusion matrix for binary predictions."""

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=[LABEL_TO_NAME[0], LABEL_TO_NAME[1]],
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig