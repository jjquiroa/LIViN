"""Multilabel metrics and per-label threshold selection."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)

from labels import LABELS


def tune_thresholds(y_true: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Choose an F1-maximizing threshold per label on validation only."""
    thresholds = np.full(y_true.shape[1], 0.5, dtype=np.float32)
    candidates = np.linspace(0.05, 0.95, 91)
    for label_index in range(y_true.shape[1]):
        truth = y_true[:, label_index].astype(np.uint8)
        if truth.sum() == 0 or truth.sum() == len(truth):
            continue
        best_f1 = -1.0
        best_threshold = 0.5
        scores = probabilities[:, label_index]
        for threshold in candidates:
            pred = (scores >= threshold).astype(np.uint8)
            tp = int(np.sum((pred == 1) & (truth == 1)))
            fp = int(np.sum((pred == 1) & (truth == 0)))
            fn = int(np.sum((pred == 0) & (truth == 1)))
            denominator = 2 * tp + fp + fn
            f1 = (2 * tp / denominator) if denominator else 0.0
            if f1 > best_f1 + 1e-12 or (
                abs(f1 - best_f1) <= 1e-12 and abs(float(threshold) - 0.5) < abs(best_threshold - 0.5)
            ):
                best_f1 = f1
                best_threshold = float(threshold)
        thresholds[label_index] = best_threshold
    return thresholds


def calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    thresholds: np.ndarray | float = 0.5,
) -> dict:
    y_true = np.asarray(y_true, dtype=np.uint8)
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if np.isscalar(thresholds):
        threshold_array = np.full(y_true.shape[1], float(thresholds), dtype=np.float32)
    else:
        threshold_array = np.asarray(thresholds, dtype=np.float32)
    predictions = (probabilities >= threshold_array.reshape(1, -1)).astype(np.uint8)

    per_label = {}
    f1_values, precision_values, recall_values, ap_values, brier_values, ece_values = [], [], [], [], [], []
    for index, label in enumerate(LABELS):
        truth = y_true[:, index]
        pred = predictions[:, index]
        precision = float(precision_score(truth, pred, zero_division=0))
        recall = float(recall_score(truth, pred, zero_division=0))
        f1 = float(f1_score(truth, pred, zero_division=0))
        try:
            average_precision = float(average_precision_score(truth, probabilities[:, index])) if truth.sum() else 0.0
        except ValueError:
            average_precision = 0.0
        brier = float(brier_score_loss(truth, probabilities[:, index]))
        # Expected calibration error (10 equal-width probability bins).
        ece = 0.0
        bin_edges = np.linspace(0.0, 1.0, 11)
        for bin_index in range(10):
            low, high = bin_edges[bin_index], bin_edges[bin_index + 1]
            if bin_index == 9:
                mask = (probabilities[:, index] >= low) & (probabilities[:, index] <= high)
            else:
                mask = (probabilities[:, index] >= low) & (probabilities[:, index] < high)
            if np.any(mask):
                confidence = float(np.mean(probabilities[mask, index]))
                observed = float(np.mean(truth[mask]))
                ece += float(np.mean(mask)) * abs(confidence - observed)
        per_label[label] = {
            "threshold": float(threshold_array[index]),
            "support_positive": int(truth.sum()),
            "predicted_positive": int(pred.sum()),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "pr_auc_average_precision": average_precision,
            "brier_score": brier,
            "expected_calibration_error_10_bins": float(ece),
        }
        f1_values.append(f1)
        precision_values.append(precision)
        recall_values.append(recall)
        ap_values.append(average_precision)
        brier_values.append(brier)
        ece_values.append(float(ece))

    neutral_idx = LABELS.index("emotional_neutral")
    emotion_indices = [i for i, name in enumerate(LABELS) if name.startswith("emotional_") and name != "emotional_neutral"]
    neutral_conflicts = int(np.sum((predictions[:, neutral_idx] == 1) & (predictions[:, emotion_indices].sum(axis=1) > 0)))

    return {
        "macro_f1": float(np.mean(f1_values)),
        "micro_f1": float(f1_score(y_true, predictions, average="micro", zero_division=0)),
        "macro_precision": float(np.mean(precision_values)),
        "macro_recall": float(np.mean(recall_values)),
        "macro_pr_auc_average_precision": float(np.mean(ap_values)),
        "macro_brier_score": float(np.mean(brier_values)),
        "macro_expected_calibration_error_10_bins": float(np.mean(ece_values)),
        "hamming_loss": float(hamming_loss(y_true, predictions)),
        "exact_match_ratio": float(accuracy_score(y_true, predictions)),
        "neutral_emotion_conflicts": neutral_conflicts,
        "rows": int(y_true.shape[0]),
        "per_label": per_label,
    }


def save_metrics(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
