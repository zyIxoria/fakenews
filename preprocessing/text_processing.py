"""Text normalization and tokenization utilities."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Final, Iterable

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from utils.constants import NON_ALPHA_PATTERN, URL_PATTERN, WHITESPACE_PATTERN

_WORD_TOKENIZER_RESOURCE: Final[str] = "tokenizers/punkt"
_STOPWORDS_RESOURCE: Final[str] = "corpora/stopwords"
_FALLBACK_STOPWORDS: Final[set[str]] = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
    "this",
    "these",
    "those",
    "you",
    "your",
    "i",
    "we",
    "they",
    "them",
    "their",
    "or",
    "but",
    "not",
    "have",
    "had",
    "do",
    "does",
    "did",
    "so",
    "if",
    "than",
    "then",
    "there",
    "here",
    "out",
    "up",
    "down",
    "over",
    "under",
}


def _ensure_nltk_resource(resource_path: str, download_name: str) -> None:
    """Ensure an NLTK resource is available locally."""

    try:
        nltk.data.find(resource_path)
    except LookupError:  # pragma: no cover - depends on local environment
        nltk.download(download_name, quiet=True)


@lru_cache(maxsize=1)
def get_stopwords() -> set[str]:
    """Return the cached English stopword set."""

    try:
        _ensure_nltk_resource(_STOPWORDS_RESOURCE, "stopwords")
        return set(stopwords.words("english"))
    except Exception:  # pragma: no cover - fallback for offline environments
        return set(_FALLBACK_STOPWORDS)


def tokenize_text(text: str) -> list[str]:
    """Tokenize text into terms using NLTK when available."""

    try:
        _ensure_nltk_resource(_WORD_TOKENIZER_RESOURCE, "punkt")
        return word_tokenize(text)
    except Exception:  # pragma: no cover - fallback for offline environments
        return re.findall(r"[a-z]+", text.lower())


def clean_text(text: str) -> str:
    """Lowercase and remove URLs, punctuation, numbers, and special characters."""

    normalized = "" if text is None else str(text)
    normalized = normalized.lower()
    normalized = re.sub(URL_PATTERN, " ", normalized)
    normalized = re.sub(r"\d+", " ", normalized)
    normalized = re.sub(NON_ALPHA_PATTERN, " ", normalized)
    normalized = re.sub(WHITESPACE_PATTERN, " ", normalized)
    return normalized.strip()


def preprocess_text(text: str) -> str:
    """Clean, tokenize, and remove stopwords from a text string."""

    cleaned = clean_text(text)
    if not cleaned:
        return ""

    tokens = tokenize_text(cleaned)
    stopword_set = get_stopwords()
    filtered_tokens = [
        token for token in tokens if token.isalpha() and token not in stopword_set
    ]
    return " ".join(filtered_tokens)


def preprocess_corpus(texts: Iterable[str] | pd.Series) -> list[str]:
    """Preprocess an iterable of text values into model-ready strings."""

    return [preprocess_text(text) for text in texts]