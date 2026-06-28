"""Text normalisation for the classical baselines.

Only the SVM/TF-IDF and TextCNN paths use this — the transformer models keep the
raw text and rely on their own subword tokenizers (and casing, for the cased
Turkish checkpoint). Lower-casing is Turkish-aware: a naive ``str.lower`` turns
``I`` into ``i`` instead of ``ı`` and mangles ``İ``.
"""
from __future__ import annotations

import re

import pandas as pd

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"[@#]\w+")
_NON_WORD = re.compile(r"[^\wçğıöşü\s]+", re.UNICODE)
_SPACE = re.compile(r"\s+")

# Common Turkish function words; kept short on purpose — aggressive stopword
# lists tend to hurt sentiment models by dropping negations and intensifiers.
TURKISH_STOPWORDS = {
    "ve", "ile", "de", "da", "ki", "bu", "şu", "o", "bir", "için", "ama", "fakat",
    "ya", "ise", "gibi", "kadar", "daha", "en", "çok", "her", "ne", "mi", "mu",
    "mı", "mü", "the", "a", "an",
}


def turkish_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def clean_text(text: str, *, lower: bool = True, drop_digits: bool = False) -> str:
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    if lower:
        text = turkish_lower(text)
    if drop_digits:
        text = re.sub(r"\d+", " ", text)
    text = _NON_WORD.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


def normalise_series(series: pd.Series, **kwargs) -> pd.Series:
    return series.astype(str).map(lambda s: clean_text(s, **kwargs))
