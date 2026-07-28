from __future__ import annotations

import numpy as np


def macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, classes: list[int]) -> float:
    values = []
    for cls in classes:
        tp = int(((y_true == cls) & (y_pred == cls)).sum())
        fp = int(((y_true != cls) & (y_pred == cls)).sum())
        fn = int(((y_true == cls) & (y_pred != cls)).sum())
        if tp == 0 and fp == 0 and fn == 0:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(values)) if values else 0.0


def binary_event_metrics_np(y_true: np.ndarray, y_pred: np.ndarray, positive_classes: set[int]) -> dict[str, float]:
    true_positive_event = np.isin(y_true, list(positive_classes))
    pred_positive_event = np.isin(y_pred, list(positive_classes))
    tp = int((true_positive_event & pred_positive_event).sum())
    fp = int((~true_positive_event & pred_positive_event).sum())
    fn = int((true_positive_event & ~pred_positive_event).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    pod = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * pod / (precision + pod) if precision + pod else 0.0
    far = fp / (tp + fp) if tp + fp else 0.0
    csi = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {
        "precision": float(precision),
        "pod": float(pod),
        "f1": float(f1),
        "far": float(far),
        "csi": float(csi),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }

