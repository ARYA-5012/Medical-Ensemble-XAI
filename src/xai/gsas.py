"""
Grad-CAM Spatial Agreement Score (GSAS) — Novel Metric.

Measures whether two models in an ensemble agree not just on WHAT
they predict, but on WHERE they look.  This is the core novel
contribution of this research.

Formulation
-----------
    GSAS = IoU(binarize(GradCAM_M1), binarize(GradCAM_M2))
           × confidence × (1 − uncertainty)

Interpretation:
    GSAS > 0.7  → High trust: both models agree on what AND where
    GSAS 0.4–0.7 → Medium trust: flag for radiologist review
    GSAS < 0.4  → Low trust: models disagree → reject prediction

Why This Matters
----------------
Clinicians don't just need correct predictions — they need
**trustworthy reasoning**. If two models predict "Cardiomegaly"
but one looks at the heart and the other at the lung field,
the ensemble prediction should NOT be trusted.

GSAS quantifies this spatial agreement as a single trust metric.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

logger = logging.getLogger(__name__)


@dataclass
class GSASResult:
    """Result container for the GSAS metric."""

    # Core scores
    raw_iou: float              # IoU between binarized heatmaps
    weighted_score: float       # IoU weighted by confidence × (1 - uncertainty)
    gsas_score: float           # Final GSAS score (= weighted_score)

    # Trust classification
    trust_level: str            # "high" / "medium" / "low"

    # Diagnostic details
    heatmap1_coverage: float    # Fraction of image activated by model 1
    heatmap2_coverage: float    # Fraction of image activated by model 2
    intersection_area: float    # Number of pixels in intersection
    union_area: float           # Number of pixels in union

    # Inputs used
    confidence: float
    uncertainty: float


def compute_gsas(
    heatmap1: np.ndarray,
    heatmap2: np.ndarray,
    confidence1: float = 1.0,
    confidence2: float = 1.0,
    uncertainty1: float = 0.0,
    uncertainty2: float = 0.0,
    binarize_threshold: float = 0.5,
    smoothing_sigma: float = 1.0,
    high_trust_threshold: float = 0.7,
    medium_trust_threshold: float = 0.4,
) -> GSASResult:
    """Compute the Grad-CAM Spatial Agreement Score.

    Parameters
    ----------
    heatmap1 : np.ndarray
        Grad-CAM heatmap from model 1, shape ``(H, W)``, values in [0, 1].
    heatmap2 : np.ndarray
        Grad-CAM heatmap from model 2, same shape.
    confidence1, confidence2 : float
        Prediction confidence (max probability) of each model.
    uncertainty1, uncertainty2 : float
        Predictive uncertainty (normalized entropy) of each model.
    binarize_threshold : float
        Threshold for converting heatmaps to binary masks.
    smoothing_sigma : float
        Gaussian smoothing sigma applied before binarization.
    high_trust_threshold : float
        GSAS above this → "high" trust.
    medium_trust_threshold : float
        GSAS above this → "medium" trust.

    Returns
    -------
    GSASResult
        Complete GSAS analysis.
    """
    # ── Step 1: Resize heatmaps to same dimension ───────────────────────
    if heatmap1.shape != heatmap2.shape:
        target_h = max(heatmap1.shape[0], heatmap2.shape[0])
        target_w = max(heatmap1.shape[1], heatmap2.shape[1])
        heatmap1 = cv2.resize(heatmap1, (target_w, target_h))
        heatmap2 = cv2.resize(heatmap2, (target_w, target_h))

    # ── Step 2: Normalize to [0, 1] ────────────────────────────────────
    heatmap1 = _normalize_heatmap(heatmap1)
    heatmap2 = _normalize_heatmap(heatmap2)

    # ── Step 3: Gaussian smoothing (reduce noise) ──────────────────────
    if smoothing_sigma > 0:
        heatmap1 = gaussian_filter(heatmap1, sigma=smoothing_sigma)
        heatmap2 = gaussian_filter(heatmap2, sigma=smoothing_sigma)
        # Re-normalize after smoothing
        heatmap1 = _normalize_heatmap(heatmap1)
        heatmap2 = _normalize_heatmap(heatmap2)

    # ── Step 4: Binarize ───────────────────────────────────────────────
    mask1 = (heatmap1 >= binarize_threshold).astype(np.float32)
    mask2 = (heatmap2 >= binarize_threshold).astype(np.float32)

    # ── Step 5: Compute IoU ────────────────────────────────────────────
    intersection = np.sum(mask1 * mask2)
    union = np.sum(np.clip(mask1 + mask2, 0, 1))

    if union == 0:
        # Both heatmaps are empty → perfect agreement on "nothing"
        raw_iou = 1.0
    else:
        raw_iou = float(intersection / union)

    # ── Step 6: Weight by confidence and uncertainty ───────────────────
    # Average confidence across both models
    avg_confidence = (confidence1 + confidence2) / 2.0
    # Average uncertainty across both models
    avg_uncertainty = (uncertainty1 + uncertainty2) / 2.0

    # GSAS = IoU × confidence × (1 - uncertainty)
    weighting_factor = avg_confidence * (1.0 - avg_uncertainty)
    weighted_score = raw_iou * weighting_factor

    # ── Step 7: Classify trust level ───────────────────────────────────
    if weighted_score >= high_trust_threshold:
        trust_level = "high"
    elif weighted_score >= medium_trust_threshold:
        trust_level = "medium"
    else:
        trust_level = "low"

    # ── Coverage statistics ────────────────────────────────────────────
    total_pixels = float(mask1.shape[0] * mask1.shape[1])
    coverage1 = float(np.sum(mask1)) / total_pixels
    coverage2 = float(np.sum(mask2)) / total_pixels

    result = GSASResult(
        raw_iou=raw_iou,
        weighted_score=weighted_score,
        gsas_score=weighted_score,
        trust_level=trust_level,
        heatmap1_coverage=coverage1,
        heatmap2_coverage=coverage2,
        intersection_area=float(intersection),
        union_area=float(union),
        confidence=avg_confidence,
        uncertainty=avg_uncertainty,
    )

    logger.debug(
        f"GSAS: IoU={raw_iou:.3f}, weighted={weighted_score:.3f}, "
        f"trust={trust_level}, coverage1={coverage1:.2%}, "
        f"coverage2={coverage2:.2%}"
    )

    return result


def compute_gsas_batch(
    heatmaps1: list[np.ndarray],
    heatmaps2: list[np.ndarray],
    confidences1: list[float],
    confidences2: list[float],
    uncertainties1: list[float],
    uncertainties2: list[float],
    **kwargs,
) -> list[GSASResult]:
    """Compute GSAS for a batch of heatmap pairs.

    Parameters
    ----------
    heatmaps1, heatmaps2 : list[np.ndarray]
        Lists of Grad-CAM heatmaps from model 1 and model 2.
    confidences1, confidences2 : list[float]
        Per-sample confidences.
    uncertainties1, uncertainties2 : list[float]
        Per-sample uncertainties.
    **kwargs
        Additional arguments passed to ``compute_gsas``.

    Returns
    -------
    list[GSASResult]
    """
    results = []
    for h1, h2, c1, c2, u1, u2 in zip(
        heatmaps1, heatmaps2, confidences1, confidences2,
        uncertainties1, uncertainties2,
    ):
        results.append(compute_gsas(h1, h2, c1, c2, u1, u2, **kwargs))
    return results


def compute_gsas_statistics(results: list[GSASResult]) -> dict:
    """Compute dataset-level GSAS statistics.

    Parameters
    ----------
    results : list[GSASResult]
        GSAS results for the entire dataset.

    Returns
    -------
    dict
        Summary statistics: mean, std, median, trust distribution.
    """
    scores = [r.gsas_score for r in results]
    ious = [r.raw_iou for r in results]
    trust_levels = [r.trust_level for r in results]

    return {
        "mean_gsas": float(np.mean(scores)),
        "std_gsas": float(np.std(scores)),
        "median_gsas": float(np.median(scores)),
        "min_gsas": float(np.min(scores)),
        "max_gsas": float(np.max(scores)),
        "mean_iou": float(np.mean(ious)),
        "trust_distribution": {
            "high": trust_levels.count("high") / len(trust_levels),
            "medium": trust_levels.count("medium") / len(trust_levels),
            "low": trust_levels.count("low") / len(trust_levels),
        },
        "total_samples": len(results),
    }


# ── Private helpers ──────────────────────────────────────────────────────────

def _normalize_heatmap(heatmap: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Min-max normalize a heatmap to [0, 1]."""
    h_min = heatmap.min()
    h_max = heatmap.max()
    if h_max - h_min < eps:
        return np.zeros_like(heatmap)
    return (heatmap - h_min) / (h_max - h_min)
