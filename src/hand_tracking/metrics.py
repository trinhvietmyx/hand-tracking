"""Small dependency-free classification metrics for fixed application labels."""

import numpy as np

from .labels import CLASS_NAMES


def classification_metrics(targets, predictions, *, class_names=CLASS_NAMES) -> dict:
    """Score the selected class order, giving absent classes a rate of zero."""
    class_count = len(class_names)
    targets = np.asarray(targets)
    predictions = np.asarray(predictions)
    if (targets.ndim != 1 or predictions.shape != targets.shape or not len(targets)
            or not np.issubdtype(targets.dtype, np.integer)
            or not np.issubdtype(predictions.dtype, np.integer)
            or np.any(targets < 0) or np.any(targets >= class_count)
            or np.any(predictions < 0) or np.any(predictions >= class_count)):
        raise ValueError("Targets and predictions must be non-empty application class IDs.")
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(matrix, (targets, predictions), 1)
    per_class = {}
    for index, name in enumerate(class_names):
        true_positive = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted = int(matrix[:, index].sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    macro_precision = float(np.mean([value["precision"] for value in per_class.values()]))
    macro_recall = float(np.mean([value["recall"] for value in per_class.values()]))
    macro_f1 = float(np.mean([value["f1"] for value in per_class.values()]))
    return {
        "samples": len(targets),
        "correct": int(matrix.trace()),
        "accuracy": float(matrix.trace() / len(targets)),
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "balanced_accuracy": macro_recall,
        "macro_f1": macro_f1,
        "class_names": list(class_names),
        "per_class": per_class,
        "confusion_matrix_axes": {"rows": "actual", "columns": "predicted"},
        "confusion_matrix": matrix.tolist(),
    }

