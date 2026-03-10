"""
Evaluation metrics for the ensemble medical imaging system.

Computes standard classification metrics (AUC-ROC, F1, accuracy)
plus research-specific metrics (ECE, GSAS statistics).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


def compute_auc_roc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    average: str = "macro",
) -> Dict[str, float]:
    """Compute AUC-ROC per-class and macro-averaged.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth labels, shape ``(N, num_classes)``.
    y_pred : np.ndarray
        Predicted probabilities, shape ``(N, num_classes)``.
    class_names : list[str] | None
        Human-readable class names.
    average : str
        Averaging strategy for macro AUC.

    Returns
    -------
    dict[str, float]
        Per-class and macro AUC-ROC scores.
    """
    num_classes = y_true.shape[1]
    results = {}

    for i in range(num_classes):
        name = class_names[i] if class_names else f"class_{i}"
        try:
            auc = roc_auc_score(y_true[:, i], y_pred[:, i])
            results[f"auc_{name}"] = auc
        except ValueError:
            # Only one class present in y_true
            results[f"auc_{name}"] = float("nan")
            logger.warning(f"AUC undefined for {name} (single class)")

    # Macro average
    valid_aucs = [v for v in results.values() if not np.isnan(v)]
    results["auc_macro"] = float(np.mean(valid_aucs)) if valid_aucs else 0.0

    return results


def compute_f1(
    y_true: np.ndarray,
    y_pred_binary: np.ndarray,
    class_names: Optional[List[str]] = None,
    average: str = "macro",
) -> Dict[str, float]:
    """Compute F1 score per-class and macro.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth, shape ``(N, C)`` binary.
    y_pred_binary : np.ndarray
        Binarized predictions, shape ``(N, C)``.
    class_names : list[str] | None
        Class names.

    Returns
    -------
    dict[str, float]
    """
    num_classes = y_true.shape[1]
    results = {}

    for i in range(num_classes):
        name = class_names[i] if class_names else f"class_{i}"
        results[f"f1_{name}"] = float(
            f1_score(y_true[:, i], y_pred_binary[:, i], zero_division=0)
        )

    results["f1_macro"] = float(
        f1_score(y_true, y_pred_binary, average="macro", zero_division=0)
    )

    return results


def compute_accuracy(
    y_true: np.ndarray,
    y_pred_binary: np.ndarray,
) -> Dict[str, float]:
    """Compute subset accuracy and per-class accuracy.

    Parameters
    ----------
    y_true, y_pred_binary : np.ndarray
        Shape ``(N, C)``.

    Returns
    -------
    dict[str, float]
    """
    # Exact match (strict multi-label accuracy)
    exact_match = float(np.mean(
        np.all(y_true == y_pred_binary, axis=1)
    ))

    # Per-sample accuracy (Hamming-like)
    per_sample = float(np.mean(y_true == y_pred_binary))

    return {
        "exact_match_accuracy": exact_match,
        "hamming_accuracy": per_sample,
    }


def compute_ece(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE).

    Measures how well predicted probabilities match actual
    frequencies. A well-calibrated model has ECE ≈ 0.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth labels (binary), shape ``(N,)`` or flattened.
    y_pred : np.ndarray
        Predicted probabilities, shape ``(N,)`` or flattened.
    n_bins : int
        Number of calibration bins.

    Returns
    -------
    float
        ECE value in [0, 1].
    """
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(y_pred_flat)

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (y_pred_flat >= lo) & (y_pred_flat < hi)
        count = np.sum(mask)

        if count == 0:
            continue

        avg_confidence = np.mean(y_pred_flat[mask])
        avg_accuracy = np.mean(y_true_flat[mask])
        ece += (count / total) * abs(avg_accuracy - avg_confidence)

    return float(ece)


class EnsembleEvaluator:
    """Full evaluation pipeline for the ensemble system.

    Computes all metrics including AUC-ROC, F1, accuracy, ECE, and
    GSAS statistics in a single pass.

    Parameters
    ----------
    class_names : list[str] | None
        Human-readable disease names.
    threshold : float
        Decision threshold for binarizing probabilities.
    """

    def __init__(
        self,
        class_names: Optional[List[str]] = None,
        threshold: float = 0.5,
    ) -> None:
        self.class_names = class_names
        self.threshold = threshold

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred_probs: np.ndarray,
        gsas_results: Optional[list] = None,
        uncertainties: Optional[np.ndarray] = None,
    ) -> Dict[str, any]:
        """Run full evaluation.

        Parameters
        ----------
        y_true : np.ndarray
            Ground truth, shape ``(N, C)``.
        y_pred_probs : np.ndarray
            Predicted probabilities, shape ``(N, C)``.
        gsas_results : list[GSASResult] | None
            Optional GSAS results for trust analysis.
        uncertainties : np.ndarray | None
            Optional per-sample uncertainty values.

        Returns
        -------
        dict
            Comprehensive metrics dictionary.
        """
        # Binarize predictions
        y_pred_binary = (y_pred_probs >= self.threshold).astype(np.float32)

        # Standard metrics
        metrics = {}
        metrics.update(compute_auc_roc(y_true, y_pred_probs, self.class_names))
        metrics.update(compute_f1(y_true, y_pred_binary, self.class_names))
        metrics.update(compute_accuracy(y_true, y_pred_binary))
        metrics["ece"] = compute_ece(y_true, y_pred_probs)

        # GSAS statistics
        if gsas_results:
            from src.xai.gsas import compute_gsas_statistics
            gsas_stats = compute_gsas_statistics(gsas_results)
            metrics["gsas"] = gsas_stats

        # Uncertainty statistics
        if uncertainties is not None:
            metrics["uncertainty"] = {
                "mean": float(np.mean(uncertainties)),
                "std": float(np.std(uncertainties)),
                "high_uncertainty_ratio": float(
                    np.mean(uncertainties >= 0.7)
                ),
            }

        logger.info(
            f"Evaluation: AUC={metrics['auc_macro']:.4f}, "
            f"F1={metrics['f1_macro']:.4f}, ECE={metrics['ece']:.4f}"
        )

        return metrics
