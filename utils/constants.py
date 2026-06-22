"""Shared constants for the fake news detection project."""

from __future__ import annotations

from pathlib import Path
from typing import Final

DATA_DIR: Final[Path] = Path("data")
MODELS_DIR: Final[Path] = Path("models")
RESULTS_DIR: Final[Path] = Path("results")

FAKE_CSV_PATH: Final[Path] = DATA_DIR / "Fake.csv"
REAL_CSV_PATH: Final[Path] = DATA_DIR / "True.csv"

NEWS_COLUMNS: Final[tuple[str, ...]] = ("title", "text", "subject", "date")
TITLE_COLUMN: Final[str] = "title"
TEXT_COLUMN: Final[str] = "text"
SUBJECT_COLUMN: Final[str] = "subject"
DATE_COLUMN: Final[str] = "date"
CONTENT_COLUMN: Final[str] = "content"
LABEL_COLUMN: Final[str] = "label"

LABEL_FAKE: Final[int] = 0
LABEL_REAL: Final[int] = 1
LABEL_TO_NAME: Final[dict[int, str]] = {LABEL_FAKE: "Fake", LABEL_REAL: "Real"}
NAME_TO_LABEL: Final[dict[str, int]] = {"Fake": LABEL_FAKE, "Real": LABEL_REAL}

TFIDF_MAX_FEATURES: Final[int] = 5000
TFIDF_NGRAM_RANGE: Final[tuple[int, int]] = (1, 2)

TEST_SIZE: Final[float] = 0.2
RANDOM_STATE: Final[int] = 42

MODEL_FILENAMES: Final[dict[str, str]] = {
    "logistic_regression": "logistic_regression_model.pkl",
    "naive_bayes": "naive_bayes_model.pkl",
    "random_forest": "random_forest_model.pkl",
    "linear_svm": "linear_svm_model.pkl",
    "ensemble_voting": "ensemble_voting_model.pkl",
    "tfidf_vectorizer": "tfidf_vectorizer.pkl",
}

MODEL_DISPLAY_NAMES: Final[dict[str, str]] = {
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Multinomial Naive Bayes",
    "random_forest": "Random Forest",
    "linear_svm": "Linear SVM",
    "ensemble_voting": "Ensemble Voting (LR+RF+NB)",
}

PREDICTION_MODEL_KEYS: Final[tuple[str, ...]] = (
    "logistic_regression",
    "naive_bayes",
    "random_forest",
    "linear_svm",
    "ensemble_voting",
)

URL_PATTERN: Final[str] = r"https?://\S+|www\.\S+"
NON_ALPHA_PATTERN: Final[str] = r"[^a-z\s]"
WHITESPACE_PATTERN: Final[str] = r"\s+"