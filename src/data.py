"""Dataset loading, label encoding and reproducible splitting.

Two sources are supported, in priority order: an explicit local CSV
(``--dataset``) and the preset's named HuggingFace dataset (the default,
downloaded on first run and cached afterwards). Whatever the source, data is
normalised to two columns (``text``, ``label``) with integer labels and a
human-readable ``label_names`` list.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config

# Canonical sentiment vocabulary so string labels from different datasets
# (Turkish or English) collapse onto the same integer codes.
_NEGATIVE = {"negative", "negatif", "olumsuz", "neg", "bad", "0", "kotu", "kötü"}
_NEUTRAL = {"neutral", "notr", "nötr", "tarafsiz", "tarafsız", "neu"}
_POSITIVE = {"positive", "pozitif", "olumlu", "pos", "good", "1", "iyi"}
_ORDER = {"negative": 0, "neutral": 1, "positive": 2}


@dataclass
class Dataset:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    label_names: list[str]

    @property
    def num_labels(self) -> int:
        return len(self.label_names)

    def describe(self) -> str:
        return (f"{len(self.train)} train / {len(self.val)} val / {len(self.test)} test, "
                f"{self.num_labels} classes {self.label_names}")


def texts_labels(df: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    return df[config.TEXT_COLUMN].tolist(), df[config.LABEL_COLUMN].to_numpy()


def _pick_column(columns, preferred: str, candidates) -> str:
    lower = {c.lower(): c for c in columns}
    for name in (preferred, *candidates):
        if name and name.lower() in lower:
            return lower[name.lower()]
    raise KeyError(f"none of {(preferred, *candidates)} found in {list(columns)}")


def _encode_labels(raw: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Map arbitrary labels to contiguous ints and return friendly class names."""
    if pd.api.types.is_numeric_dtype(raw):
        codes = raw.astype(int).to_numpy()
        # Negative labels are sentinels for unlabelled rows (e.g. the GLUE/SST-2
        # test split uses -1); they are filtered out in ``_normalise`` and must
        # not define a class.
        classes = sorted(c for c in np.unique(codes).tolist() if c >= 0)
        if classes == [0, 1]:
            return codes, ["negative", "positive"]
        return codes, [str(c) for c in classes]

    canonical = {}
    for value in raw.astype(str).str.strip().unique():
        key = value.lower()
        if key in _NEGATIVE:
            canonical[value] = "negative"
        elif key in _POSITIVE:
            canonical[value] = "positive"
        elif key in _NEUTRAL:
            canonical[value] = "neutral"

    if len(canonical) == raw.astype(str).str.strip().nunique():
        names = sorted(set(canonical.values()), key=lambda n: _ORDER[n])
        index = {n: i for i, n in enumerate(names)}
        codes = raw.astype(str).str.strip().map(canonical).map(index).to_numpy()
        return codes, names

    cats = pd.Categorical(raw.astype(str).str.strip())
    return cats.codes.astype(int), list(cats.categories)


def _normalise(df: pd.DataFrame, text_field: str, label_field: str) -> tuple[pd.DataFrame, list[str]]:
    text_col = _pick_column(df.columns, text_field, config.TEXT_FIELD_CANDIDATES)
    label_col = _pick_column(df.columns, label_field, config.LABEL_FIELD_CANDIDATES)

    text = df[text_col].astype(str)
    codes, names = _encode_labels(df[label_col])
    out = pd.DataFrame({config.TEXT_COLUMN: text.to_numpy(), config.LABEL_COLUMN: codes})
    out = out[(out[config.LABEL_COLUMN] >= 0) & (out[config.TEXT_COLUMN].str.strip() != "")]
    return out.dropna().reset_index(drop=True), names


def _from_huggingface(preset: config.DatasetPreset) -> pd.DataFrame:
    from datasets import concatenate_datasets, load_dataset  # lazy, optional dep

    bundle = load_dataset(preset.hf_path, preset.hf_config)
    frame = concatenate_datasets(list(bundle.values())).to_pandas()
    return frame


def _raw_two_col(df: pd.DataFrame, text_field: str, label_field: str) -> pd.DataFrame:
    """A ``text,label`` frame with the *original* labels, for caching to disk.

    Storing the raw labels (not the encoded integer codes) means re-reading the
    cache reproduces the human-readable class names through ``_normalise``.
    """
    text_col = _pick_column(df.columns, text_field, config.TEXT_FIELD_CANDIDATES)
    label_col = _pick_column(df.columns, label_field, config.LABEL_FIELD_CANDIDATES)
    return pd.DataFrame({
        config.TEXT_COLUMN: df[text_col].astype(str).to_numpy(),
        config.LABEL_COLUMN: df[label_col].to_numpy(),
    })


def _load_frame(preset: config.DatasetPreset, csv_path: Path | None):
    if csv_path is not None:
        df = pd.read_csv(csv_path)
        return _normalise(df, preset.text_field, preset.label_field), f"csv:{csv_path.name}"

    # Prefer the committed in-repo cache so cloned repos run offline, no download.
    cache = config.cache_path(preset.key)
    if cache.exists():
        df = pd.read_csv(cache)
        return _normalise(df, config.TEXT_COLUMN, config.LABEL_COLUMN), f"cache:{cache.name}"

    if not preset.hf_path:
        raise ValueError(
            f"preset '{preset.key}' has no HuggingFace dataset; pass --dataset path/to.csv")

    try:
        df = _from_huggingface(preset)
    except Exception as exc:  # noqa: BLE001 — surface a clear, actionable error
        raise RuntimeError(
            f"failed to load HuggingFace dataset '{preset.hf_path}' "
            f"({type(exc).__name__}: {exc}). Check your network connection, or pass "
            f"--dataset path/to.csv to use a local CSV instead."
        ) from exc

    # Cache the normalised data in the repo for reuse and for committing.
    raw = _raw_two_col(df, preset.text_field, preset.label_field)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_csv(cache, index=False)  # .csv.gz → pandas gzips by extension
    print(f"[data] cached {len(raw)} rows -> {cache}")
    return _normalise(raw, config.TEXT_COLUMN, config.LABEL_COLUMN), f"hf:{preset.hf_path}"


def _subsample(df: pd.DataFrame, max_samples: int | None, seed: int) -> pd.DataFrame:
    if max_samples is None or len(df) <= max_samples:
        return df
    frac = max_samples / len(df)
    # ``groupby(...).sample`` keeps every column (unlike ``groupby(...).apply``,
    # which drops the grouping column on pandas >= 2.2) and samples per class.
    return (df.groupby(config.LABEL_COLUMN, group_keys=False)
              .sample(frac=frac, random_state=seed)
              .reset_index(drop=True))


def load_dataset(
    preset: config.DatasetPreset,
    csv_path: Path | None = None,
    max_samples: int | None = None,
    seed: int = config.RANDOM_STATE,
) -> Dataset:
    (frame, label_names), source = _load_frame(preset, csv_path)
    frame = _subsample(frame, max_samples, seed)
    print(f"[data] source={source}, {len(frame)} rows after filtering")

    y = frame[config.LABEL_COLUMN]
    train_val, test = train_test_split(
        frame, test_size=config.TEST_SIZE, random_state=seed, stratify=y)
    val_fraction = config.VAL_SIZE / (1.0 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_fraction, random_state=seed,
        stratify=train_val[config.LABEL_COLUMN])

    return Dataset(
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
        label_names,
    )
