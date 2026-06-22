"""Training, evaluation, and persistence for classical ML models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from evaluation.metrics import (
    compute_binary_classification_metrics,
    save_metrics_json,
    save_model_comparison_csv,
)
from utils.constants import (
    LABEL_REAL,
    LABEL_TO_NAME,
    MODEL_DISPLAY_NAMES,
    MODEL_FILENAMES,
    MODELS_DIR,
    PREDICTION_MODEL_KEYS,
    RANDOM_STATE,
    RESULTS_DIR,
    TEST_SIZE,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
)

ModelDict = dict[str, Any]


def fit_tfidf_vectorizer(
    train_texts: list[str] | pd.Series,
) -> tuple[TfidfVectorizer, Any]:
    """Fit a TF-IDF vectorizer using the project configuration."""

    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
    )
    train_matrix = vectorizer.fit_transform(train_texts)
    return vectorizer, train_matrix


def _create_models() -> ModelDict:
    """Instantiate the required classical ML models."""

    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    nb = MultinomialNB()
    rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    svm = LinearSVC(random_state=RANDOM_STATE, max_iter=5000)
    
    voting = VotingClassifier(
        estimators=[('lr', lr), ('rf', rf), ('nb', nb)],
        voting='soft'
    )

    return {
        "logistic_regression": lr,
        "naive_bayes": nb,
        "random_forest": rf,
        "linear_svm": svm,
        "ensemble_voting": voting,
    }


def train_all_models(
    train_matrix: Any,
    y_train: list[int] | pd.Series | np.ndarray,
) -> ModelDict:
    """Train all required models on the TF-IDF matrix."""

    models = _create_models()
    fitted_models: ModelDict = {}
    for model_key in PREDICTION_MODEL_KEYS:
        model = models[model_key]
        model.fit(train_matrix, y_train)
        fitted_models[model_key] = model
    return fitted_models


def _model_scores(model: Any, test_matrix: Any) -> tuple[np.ndarray, np.ndarray | None]:
    """Return predictions and a usable score/probability vector."""

    predictions = np.asarray(model.predict(test_matrix))
    score_vector: np.ndarray | None = None

    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(test_matrix), dtype=float)
        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            score_vector = probabilities[:, 1]
        else:
            score_vector = probabilities.ravel()
    elif hasattr(model, "decision_function"):
        decision_values = np.asarray(model.decision_function(test_matrix), dtype=float)
        score_vector = decision_values.ravel()

    return predictions, score_vector


def evaluate_trained_models(
    models: ModelDict,
    vectorizer: TfidfVectorizer,
    x_test_texts: list[str] | pd.Series,
    y_test: list[int] | pd.Series | np.ndarray,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Evaluate fitted models and return both comparison and detailed metrics."""

    test_matrix = vectorizer.transform(x_test_texts)
    metric_rows: list[dict[str, Any]] = []
    detailed_metrics: dict[str, dict[str, Any]] = {}

    for model_key in PREDICTION_MODEL_KEYS:
        model = models[model_key]
        predictions, score_vector = _model_scores(model, test_matrix)
        metrics = compute_binary_classification_metrics(y_test, predictions, score_vector)
        detailed_metrics[model_key] = metrics
        metric_rows.append(
            {
                "model": MODEL_DISPLAY_NAMES[model_key],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "roc_auc": metrics.get("roc_auc", float("nan")),
            }
        )

    comparison_frame = pd.DataFrame(metric_rows).sort_values("accuracy", ascending=False)
    return comparison_frame, detailed_metrics


def save_model_artifacts(
    models: ModelDict,
    vectorizer: TfidfVectorizer,
    models_dir: str | Path = MODELS_DIR,
) -> dict[str, Path]:
    """Persist the fitted models and vectorizer using joblib."""

    destination = Path(models_dir)
    destination.mkdir(parents=True, exist_ok=True)

    saved_paths: dict[str, Path] = {}
    for model_key in PREDICTION_MODEL_KEYS:
        model_path = destination / MODEL_FILENAMES[model_key]
        joblib.dump(models[model_key], model_path)
        saved_paths[model_key] = model_path

    vectorizer_path = destination / MODEL_FILENAMES["tfidf_vectorizer"]
    joblib.dump(vectorizer, vectorizer_path)
    saved_paths["tfidf_vectorizer"] = vectorizer_path
    return saved_paths


def load_model_artifacts(models_dir: str | Path = MODELS_DIR) -> dict[str, Any]:
    """Load the persisted models and vectorizer from disk."""

    source = Path(models_dir)
    artifacts: dict[str, Any] = {}

    for model_key in PREDICTION_MODEL_KEYS:
        model_path = source / MODEL_FILENAMES[model_key]
        if not model_path.exists():
            raise FileNotFoundError(f"Missing saved model artifact: {model_path}")
        artifacts[model_key] = joblib.load(model_path)

    vectorizer_path = source / MODEL_FILENAMES["tfidf_vectorizer"]
    if not vectorizer_path.exists():
        raise FileNotFoundError(f"Missing saved vectorizer artifact: {vectorizer_path}")
    artifacts["tfidf_vectorizer"] = joblib.load(vectorizer_path)
    return artifacts


def save_evaluation_artifacts(
    comparison_frame: pd.DataFrame,
    detailed_metrics: dict[str, dict[str, Any]],
    results_dir: str | Path = RESULTS_DIR,
) -> dict[str, Path]:
    """Save model comparison CSV and per-model metrics JSON files."""

    destination = Path(results_dir)
    destination.mkdir(parents=True, exist_ok=True)

    saved_paths: dict[str, Path] = {}
    comparison_path = destination / "model_comparison.csv"
    save_model_comparison_csv(comparison_frame, comparison_path)
    saved_paths["comparison_csv"] = comparison_path

    for model_key, metrics in detailed_metrics.items():
        metrics_path = destination / f"{model_key}_metrics.json"
        save_metrics_json(metrics, metrics_path)
        saved_paths[f"{model_key}_metrics"] = metrics_path

    return saved_paths


def split_training_data(
    frame: pd.DataFrame,
    *,
    text_column: str = "content",
    label_column: str = "label",
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split a labeled dataframe into train and test subsets."""

    if text_column not in frame.columns or label_column not in frame.columns:
        raise ValueError("Training dataframe must contain text and label columns.")

    x_train, x_test, y_train, y_test = train_test_split(
        frame[text_column],
        frame[label_column],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=frame[label_column],
    )
    return x_train, x_test, y_train, y_test


def _confidence_from_decision_score(score: float) -> float:
    """Convert a decision score to a confidence-like probability."""

    probability = 1.0 / (1.0 + np.exp(-score))
    return float(max(probability, 1.0 - probability))


def predict_with_model(
    model: Any,
    vectorizer: TfidfVectorizer,
    text: str,
) -> dict[str, Any]:
    """Predict a label and confidence score for a single text sample."""

    sample_matrix = vectorizer.transform([text])
    predicted_label = int(model.predict(sample_matrix)[0])

    probabilities: list[float] | None = None
    confidence: float = 0.0
    score: float | None = None

    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(sample_matrix)[0], dtype=float)
        probabilities = [float(value) for value in proba.tolist()]
        confidence = float(np.max(proba))
        if proba.size >= 2:
            score = float(proba[1])
        elif proba.size == 1:
            score = float(proba[0])
    elif hasattr(model, "decision_function"):
        decision = np.asarray(model.decision_function(sample_matrix), dtype=float).ravel()
        score = float(decision[0])
        confidence = _confidence_from_decision_score(score)

    return {
        "label": predicted_label,
        "label_name": LABEL_TO_NAME.get(predicted_label, str(predicted_label)),
        "confidence": confidence,
        "probabilities": probabilities,
        "score": score,
    }


def predict_with_selected_model(
    model_key: str,
    text: str,
    models: ModelDict,
    vectorizer: TfidfVectorizer,
) -> dict[str, Any]:
    """Predict using a selected model key from the trained model bundle."""

    if model_key not in models:
        raise KeyError(f"Unknown model key: {model_key}")
    return predict_with_model(models[model_key], vectorizer, text)