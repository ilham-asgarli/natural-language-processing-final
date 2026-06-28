"""Central configuration for the sentiment-analysis pipeline.

The project fine-tunes a RoBERTa-family model for text-classification sentiment
analysis and benchmarks it against an SVM/TF-IDF baseline, a TextCNN and BERT.
Every tunable knob — dataset presets, model checkpoints, training and search
hyperparameters — lives here so the rest of the package stays declarative.
CLI flags in ``main.py`` override the runtime values where it makes sense.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --- Reproducibility ---------------------------------------------------------
RANDOM_STATE = 42

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
# Committed, in-repo cache of the normalised datasets. The first run downloads
# from the Hub and writes ``<preset>.csv.gz`` here; later runs (and anyone who
# clones the repo) load straight from it, no download needed.
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
CHECKPOINT_DIR = ROOT / "checkpoints"


def cache_path(preset_key: str) -> Path:
    """In-repo cache file for a preset's normalised ``text,label`` data."""
    return DATA_DIR / f"{preset_key}.csv.gz"

# --- Canonical column names --------------------------------------------------
# Datasets are normalised to these two columns after loading.
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"

# Field-name candidates used to auto-detect columns in arbitrary datasets.
TEXT_FIELD_CANDIDATES = ("text", "sentence", "review", "content", "comment", "tweet")
LABEL_FIELD_CANDIDATES = ("label", "labels", "sentiment", "class", "target", "polarity")

# --- Train / validation / test split -----------------------------------------
TEST_SIZE = 0.2
VAL_SIZE = 0.1  # fraction of the *full* dataset; carved out of the train split

# --- The four models compared ------------------------------------------------
MODELS = ["svm", "cnn", "bert", "roberta"]

DISPLAY_NAMES = {
    "svm": "SVM / TF-IDF",
    "cnn": "TextCNN",
    "bert": "BERT",
    "roberta": "RoBERTa (ours)",
}

# Published literature accuracies, shown only as a reference overlay on the
# benchmark chart — never mixed with measured results.
LITERATURE_TARGETS = {"svm": 0.78, "cnn": 0.84, "bert": 0.90, "roberta": 0.94}


# --- Dataset presets ---------------------------------------------------------
@dataclass(frozen=True)
class DatasetPreset:
    """A language/domain preset: where to pull data and which checkpoints to use."""

    key: str
    hf_path: str | None        # HuggingFace hub id, or None for local-only
    hf_config: str | None      # HuggingFace dataset config (e.g. "sst2")
    text_field: str            # source text column (auto-detect falls back)
    label_field: str           # source label column (auto-detect falls back)
    roberta_ckpt: str          # RoBERTa-family checkpoint to fine-tune
    bert_ckpt: str             # BERT baseline checkpoint
    description: str


PRESETS = {
    "tr": DatasetPreset(
        key="tr",
        hf_path="winvoker/turkish-sentiment-analysis-dataset",
        hf_config=None,
        text_field="text",
        label_field="label",
        roberta_ckpt="xlm-roberta-base",
        bert_ckpt="dbmdz/bert-base-turkish-cased",
        description="Turkish 3-class sentiment (winvoker, ~493k) — XLM-RoBERTa vs BERTurk",
    ),
    "en": DatasetPreset(
        key="en",
        hf_path="stanfordnlp/sst2",
        hf_config=None,
        text_field="sentence",
        label_field="label",
        roberta_ckpt="roberta-base",
        bert_ckpt="bert-base-uncased",
        description="English SST-2 (GLUE) — RoBERTa fine-tune vs BERT",
    ),
}
DEFAULT_PRESET = "tr"


# --- Hyperparameters ---------------------------------------------------------
@dataclass
class TransformerConfig:
    """Fine-tuning settings shared by the BERT and RoBERTa runs."""

    max_length: int = 128
    batch_size: int = 16
    eval_batch_size: int = 32
    epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    fp16: bool = False  # enable on CUDA for a free speed-up


@dataclass
class CNNConfig:
    """Kim (2014) TextCNN with randomly-initialised embeddings."""

    max_length: int = 128
    max_vocab: int = 30_000
    embed_dim: int = 128
    filter_sizes: tuple[int, ...] = (3, 4, 5)
    num_filters: int = 100
    dropout: float = 0.5
    epochs: int = 8
    batch_size: int = 32
    learning_rate: float = 1e-3


@dataclass
class SVMConfig:
    """Linear SVM over TF-IDF features."""

    ngram_range: tuple[int, int] = (1, 2)
    max_features: int = 50_000
    min_df: int = 2
    sublinear_tf: bool = True
    C: float = 1.0


TRANSFORMER = TransformerConfig()
CNN = CNNConfig()
SVM = SVMConfig()

# --- Smoke-test overrides ----------------------------------------------------
# Applied by ``--smoke`` for a fast sanity run: a tiny stratified slice of the
# real dataset (downloaded from the Hub) fine-tuned with a tiny model.
SMOKE = {
    "max_samples": 400,
    "max_length": 64,
    "epochs": 1,
    # A tiny 2-layer/128-hidden BERT (~17 MB) used as a fast stand-in for both
    # transformer slots; just enough to exercise the fine-tuning path end to end.
    "roberta_ckpt": "google/bert_uncased_L-2_H-128_A-2",
    "bert_ckpt": "google/bert_uncased_L-2_H-128_A-2",
}
