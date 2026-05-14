"""
Métriques d'évaluation pour les classifieurs (accuracy, F1, top-k).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def top_k_accuracy(
    y_true: np.ndarray,
    scores: np.ndarray,
    k: int = 3,
    classes: np.ndarray | None = None,
) -> float:
    """
    Top-k accuracy : la vraie classe doit figurer parmi les k meilleurs scores.
    `scores` shape (n_samples, n_classes) dans l'ordre des classes du classifieur.
    Si `classes` est fourni, on compare avec les labels réels (ex: 35, 80, ...),
    sinon on compare avec les indices colonnes.
    """
    if k <= 1:
        pred_idx = np.argmax(scores, axis=1)
        if classes is not None:
            y_pred = np.asarray(classes)[pred_idx]
            return float(accuracy_score(y_true, y_pred))
        return float(accuracy_score(y_true, pred_idx))
    topk_idx = np.argsort(-scores, axis=1)[:, :k]
    if classes is not None:
        class_arr = np.asarray(classes)
        topk_labels = class_arr[topk_idx]
        hits = [yt in row for yt, row in zip(y_true, topk_labels)]
    else:
        hits = [yt in row for yt, row in zip(y_true, topk_idx)]
    return float(np.mean(hits))


def classification_report_dict(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray | None = None,
    classes: np.ndarray | None = None,
    labels: list[Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    if proba is not None and proba.ndim == 2:
        out["top3_accuracy"] = top_k_accuracy(y_true, proba, k=3, classes=classes)
    if labels is not None:
        out["n_classes"] = len(labels)
    return out
