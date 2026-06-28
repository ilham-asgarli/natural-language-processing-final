"""Metrics and the common result container shared by every model.

A model run is reduced to predictions on the held-out test set; this module
turns those into the accuracy / precision / recall / F1 / ROC-AUC table used for
the cross-model benchmark, plus the confusion matrix for the figures.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class ModelResult:
    key: str
    y_true: np.ndarray
    y_pred: np.ndarray
    y_score: np.ndarray  # [n, num_labels], rows sum to 1
    label_names: list[str]
    metrics: dict = field(default_factory=dict)
    history: dict | None = None
    artifact: object | None = None  # fitted pipeline or checkpoint directory

    @property
    def num_labels(self) -> int:
        return len(self.label_names)


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray, n_classes: int) -> float:
    try:
        if n_classes == 2:
            return float(roc_auc_score(y_true, y_score[:, 1]))
        return float(roc_auc_score(y_true, y_score, multi_class="ovr", average="macro"))
    except ValueError:
        return float("nan")


def compute_metrics(y_true, y_pred, y_score, label_names) -> dict:
    y_true, y_pred, y_score = map(np.asarray, (y_true, y_pred, y_score))
    n_classes = len(label_names)
    avg = "binary" if n_classes == 2 else "macro"
    kw = {"average": avg, "zero_division": 0}
    if n_classes == 2:
        kw["pos_label"] = 1
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, **kw)),
        "recall": float(recall_score(y_true, y_pred, **kw)),
        "f1": float(f1_score(y_true, y_pred, **kw)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": _roc_auc(y_true, y_score, n_classes),
    }


def make_result(key, y_true, y_pred, y_score, label_names, **extra) -> ModelResult:
    result = ModelResult(
        key=key,
        y_true=np.asarray(y_true),
        y_pred=np.asarray(y_pred),
        y_score=np.asarray(y_score),
        label_names=label_names,
        **extra,
    )
    result.metrics = compute_metrics(result.y_true, result.y_pred, result.y_score, label_names)
    return result


def confusion(result: ModelResult) -> np.ndarray:
    return confusion_matrix(result.y_true, result.y_pred, labels=range(result.num_labels))


def softmax(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)
