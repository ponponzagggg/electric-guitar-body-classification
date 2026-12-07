from __future__ import annotations

import numpy as np

from .config import CLASSES


def confusion_matrix(targets, predictions, num_classes: int = len(CLASSES)) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (np.asarray(targets), np.asarray(predictions)), 1)
    return matrix


def per_class(matrix: np.ndarray) -> dict[str, dict[str, float]]:
    report = {}
    for index, name in enumerate(CLASSES):
        hits = matrix[index, index]
        support = int(matrix[index].sum())
        predicted = matrix[:, index].sum()
        precision = hits / predicted if predicted else 0.0
        recall = hits / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report[name] = {"precision": float(precision), "recall": float(recall), "f1": float(f1), "support": support}
    return report


def macro_f1(matrix: np.ndarray) -> float:
    return float(np.mean([row["f1"] for row in per_class(matrix).values()]))


def accuracy(matrix: np.ndarray) -> float:
    return float(np.trace(matrix) / matrix.sum())


def summarize(targets, probabilities: np.ndarray, threshold: float | None = None) -> dict:
    targets = np.asarray(targets)
    predictions = probabilities.argmax(axis=1)
    matrix = confusion_matrix(targets, predictions)
    result = {
        "n": int(len(targets)),
        "acc": accuracy(matrix),
        "macro_f1": macro_f1(matrix),
        "per_class": per_class(matrix),
        "confusion": matrix.tolist(),
    }
    if threshold is not None:
        accepted = probabilities.max(axis=1) >= threshold
        correct = predictions == targets
        result["threshold"] = threshold
        result["coverage"] = float(accepted.mean())
        result["accepted_acc"] = float(correct[accepted].mean()) if accepted.any() else 0.0
        result["acc_with_unknown"] = float((correct & accepted).mean())
    return result
