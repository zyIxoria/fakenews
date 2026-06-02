"""Dataset loading and validation helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .constants import (
    CONTENT_COLUMN,
    FAKE_CSV_PATH,
    LABEL_COLUMN,
    LABEL_FAKE,
    LABEL_REAL,
    NEWS_COLUMNS,
    RANDOM_STATE,
    REAL_CSV_PATH,
    TEXT_COLUMN,
    TITLE_COLUMN,
)


def validate_news_dataset(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    """Validate the expected fake news dataset schema and normalize columns."""

    missing_columns = [column for column in NEWS_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(
            f"{source_name} is missing required columns: {', '.join(missing_columns)}"
        )

    validated = df.loc[:, list(NEWS_COLUMNS)].copy()
    for column in NEWS_COLUMNS:
        validated[column] = validated[column].fillna("").astype("string").str.strip()

    if validated.empty:
        raise ValueError(f"{source_name} does not contain any rows.")

    return validated


def build_content_column(df: pd.DataFrame) -> pd.DataFrame:
    """Create the combined content column from title and text."""

    if TITLE_COLUMN not in df.columns or TEXT_COLUMN not in df.columns:
        raise ValueError("DataFrame must contain 'title' and 'text' columns.")

    content_df = df.copy()
    title_text = content_df[TITLE_COLUMN].fillna("").astype(str).str.strip()
    body_text = content_df[TEXT_COLUMN].fillna("").astype(str).str.strip()
    content_df[CONTENT_COLUMN] = (title_text + " " + body_text).str.replace(
        r"\s+",
        " ",
        regex=True,
    ).str.strip()
    return content_df


def load_labeled_news_csv(csv_path: str | Path, label: int) -> pd.DataFrame:
    """Load a single labeled news CSV file and attach its binary label."""

    file_path = Path(csv_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    try:
        raw_df = pd.read_csv(file_path)
    except Exception as exc:  # pragma: no cover - surface parser errors clearly
        raise ValueError(f"Failed to read CSV file {file_path}: {exc}") from exc

    validated = validate_news_dataset(raw_df, file_path.name)
    labeled = build_content_column(validated)
    labeled[LABEL_COLUMN] = int(label)
    return labeled


def load_news_datasets(
    fake_csv_path: str | Path = FAKE_CSV_PATH,
    true_csv_path: str | Path = REAL_CSV_PATH,
) -> pd.DataFrame:
    """Load, validate, and combine the fake and real news datasets."""

    fake_df = load_labeled_news_csv(fake_csv_path, LABEL_FAKE)
    real_df = load_labeled_news_csv(true_csv_path, LABEL_REAL)

    combined = pd.concat([fake_df, real_df], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    return combined


def ensure_data_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the training-ready dataframe structure."""

    if CONTENT_COLUMN not in df.columns or LABEL_COLUMN not in df.columns:
        raise ValueError("Expected 'content' and 'label' columns in the dataframe.")
    if df[CONTENT_COLUMN].isna().all():
        raise ValueError("The 'content' column contains only missing values.")
    if df[LABEL_COLUMN].nunique(dropna=True) < 2:
        raise ValueError("Both label classes are required for training.")

    cleaned = df.copy()
    cleaned[CONTENT_COLUMN] = cleaned[CONTENT_COLUMN].fillna("").astype(str)
    cleaned[LABEL_COLUMN] = cleaned[LABEL_COLUMN].astype(int)
    return cleaned