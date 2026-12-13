"""Model evaluation metrics implemented with NumPy (no scikit-learn required).

Scikit-learn is blocked by Windows Smart App Control on this machine, so the
small set of metrics we need is implemented directly.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Regression
# --------------------------------------------------------------------------- #
def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    resid = y_true - y_pred
    mse = float(np.mean(resid ** 2))
    mae = float(np.mean(np.abs(resid)))
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": mae,
        "R2": r2,
    }


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def confusion_matrix(y_true, y_pred, labels) -> np.ndarray:
    labels = list(labels)
    index = {label: i for i, label in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in index and p in index:
            cm[index[t], index[p]] += 1
    return cm


def classification_metrics(y_true, y_pred, labels) -> dict:
    """Accuracy plus macro/weighted precision, recall and F1.

    Zero-division cases contribute 0 to precision/recall for that class.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(labels)

    cm = confusion_matrix(y_true, y_pred, labels)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    true_positive = np.diag(cm).astype(float)

    precision = np.divide(true_positive, predicted, out=np.zeros_like(true_positive),
                          where=predicted > 0)
    recall = np.divide(true_positive, support, out=np.zeros_like(true_positive),
                       where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)

    total = support.sum()
    weights = support / total if total > 0 else np.zeros_like(support)

    per_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }

    return {
        "accuracy": float(np.trace(cm) / total) if total > 0 else float("nan"),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "precision_weighted": float(np.sum(precision * weights)),
        "recall_weighted": float(np.sum(recall * weights)),
        "f1_weighted": float(np.sum(f1 * weights)),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "per_class": per_class,
    }


# --------------------------------------------------------------------------- #
# Ranking / recommendation
# --------------------------------------------------------------------------- #
def precision_at_k(recommended: list, relevant: set, k: int) -> float:
    if k <= 0 or not relevant:
        return 0.0
    top = recommended[:k]
    return len(set(top) & relevant) / float(k)


def recall_at_k(recommended: list, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    top = recommended[:k]
    return len(set(top) & relevant) / float(len(relevant))


def average_precision(recommended: list, relevant: set) -> float:
    if not relevant:
        return 0.0
    hits = 0
    score = 0.0
    for rank, item in enumerate(recommended, start=1):
        if item in relevant:
            hits += 1
            score += hits / rank
    return score / len(relevant)


def mean_average_precision(rec_lists: list[list], relevant_sets: list[set]) -> float:
    if not rec_lists:
        return 0.0
    return float(np.mean([average_precision(r, s) for r, s in zip(rec_lists, relevant_sets)]))
