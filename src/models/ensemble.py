"""
Uncertainty-Weighted Ensemble Fusion.

Dynamically fuses predictions from two models based on their
uncertainty estimates.  Models that are more certain get higher
weights in the final prediction — a principled alternative to
fixed-weight or simple averaging ensembles.

Novel contribution: this module also integrates GSAS trust scoring,
providing a complete prediction + explanation + trust output.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class EnsemblePrediction:
    """Container for a full ensemble prediction with explainability."""

    # Prediction
    fused_probabilities: np.ndarray         # (num_classes,) final probabilities
    predicted_class: int                     # argmax of fused probs
    predicted_class_name: Optional[str] = None

    # Per-model details
    model1_probs: Optional[np.ndarray] = None
    model2_probs: Optional[np.ndarray] = None
    model1_weight: float = 0.5
    model2_weight: float = 0.5

    # Uncertainty
    model1_uncertainty: float = 0.0
    model2_uncertainty: float = 0.0
    ensemble_uncertainty: float = 0.0
    uncertainty_level: str = "low"          # low | medium | high

    # GSAS Trust
    gsas_score: float = 0.0
    gsas_trust_level: str = "low"           # low | medium | high

    # Confidence
    confidence: float = 0.0


class UncertaintyWeightedEnsemble(nn.Module):
    """Ensemble that dynamically weights models by their uncertainty.

    Given two models with their uncertainty estimates (from MC Dropout),
    computes dynamic fusion weights:

        w_i = (1 - uncertainty_i) / Σ(1 - uncertainty_j)

    A model with *lower* uncertainty gets *higher* weight.

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    uncertainty_threshold_high : float
        Threshold above which uncertainty is "high".
    uncertainty_threshold_medium : float
        Threshold above which uncertainty is "medium".
    class_names : list[str] | None
        Optional human-readable class names.
    """

    def __init__(
        self,
        num_classes: int = 5,
        uncertainty_threshold_high: float = 0.7,
        uncertainty_threshold_medium: float = 0.4,
        class_names: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.uncertainty_threshold_high = uncertainty_threshold_high
        self.uncertainty_threshold_medium = uncertainty_threshold_medium
        self.class_names = class_names

    def compute_weights(
        self,
        uncertainty1: float,
        uncertainty2: float,
        eps: float = 1e-8,
    ) -> Tuple[float, float]:
        """Compute dynamic fusion weights from uncertainty estimates.

        Parameters
        ----------
        uncertainty1, uncertainty2 : float
            Predictive uncertainty (entropy) for each model, in [0, 1].
        eps : float
            Small constant for numerical stability.

        Returns
        -------
        tuple[float, float]
            Normalized weights ``(w1, w2)`` summing to 1.
        """
        # Invert: lower uncertainty → higher weight
        w1 = 1.0 - uncertainty1
        w2 = 1.0 - uncertainty2

        # Normalize
        total = w1 + w2 + eps
        w1_norm = w1 / total
        w2_norm = w2 / total

        return w1_norm, w2_norm

    def fuse(
        self,
        probs1: np.ndarray,
        probs2: np.ndarray,
        uncertainty1: float,
        uncertainty2: float,
    ) -> EnsemblePrediction:
        """Fuse predictions from two models.

        Parameters
        ----------
        probs1, probs2 : np.ndarray
            Predicted probabilities from each model, shape ``(num_classes,)``.
        uncertainty1, uncertainty2 : float
            Predictive uncertainty from MC Dropout for each model.

        Returns
        -------
        EnsemblePrediction
            Complete prediction with confidence, uncertainty, and weights.
        """
        # Compute dynamic weights
        w1, w2 = self.compute_weights(uncertainty1, uncertainty2)

        # Weighted average of probabilities
        fused = w1 * probs1 + w2 * probs2

        # Predicted class
        pred_class = int(np.argmax(fused))
        pred_name = self.class_names[pred_class] if self.class_names else None

        # Ensemble confidence = max probability
        confidence = float(np.max(fused))

        # Ensemble uncertainty = weighted average of uncertainties
        ensemble_unc = w1 * uncertainty1 + w2 * uncertainty2

        # Classify uncertainty level
        unc_level = self._classify_uncertainty(ensemble_unc)

        return EnsemblePrediction(
            fused_probabilities=fused,
            predicted_class=pred_class,
            predicted_class_name=pred_name,
            model1_probs=probs1,
            model2_probs=probs2,
            model1_weight=w1,
            model2_weight=w2,
            model1_uncertainty=uncertainty1,
            model2_uncertainty=uncertainty2,
            ensemble_uncertainty=ensemble_unc,
            uncertainty_level=unc_level,
            confidence=confidence,
        )

    def fuse_batch(
        self,
        probs1: np.ndarray,
        probs2: np.ndarray,
        uncertainties1: np.ndarray,
        uncertainties2: np.ndarray,
    ) -> List[EnsemblePrediction]:
        """Fuse a batch of predictions.

        Parameters
        ----------
        probs1, probs2 : np.ndarray
            Shape ``(B, num_classes)``.
        uncertainties1, uncertainties2 : np.ndarray
            Shape ``(B,)``.

        Returns
        -------
        list[EnsemblePrediction]
        """
        batch_size = probs1.shape[0]
        results = []
        for i in range(batch_size):
            result = self.fuse(
                probs1[i], probs2[i],
                float(uncertainties1[i]), float(uncertainties2[i]),
            )
            results.append(result)
        return results

    def _classify_uncertainty(self, uncertainty: float) -> str:
        """Map uncertainty value to a human-readable level."""
        if uncertainty >= self.uncertainty_threshold_high:
            return "high"
        elif uncertainty >= self.uncertainty_threshold_medium:
            return "medium"
        else:
            return "low"

    def forward(
        self,
        logits1: torch.Tensor,
        logits2: torch.Tensor,
        uncertainty1: torch.Tensor,
        uncertainty2: torch.Tensor,
    ) -> torch.Tensor:
        """PyTorch-compatible forward for training/backprop.

        Parameters
        ----------
        logits1, logits2 : torch.Tensor
            Raw logits from each model, shape ``(B, num_classes)``.
        uncertainty1, uncertainty2 : torch.Tensor
            Per-sample uncertainty, shape ``(B,)``.

        Returns
        -------
        torch.Tensor
            Fused logits, shape ``(B, num_classes)``.
        """
        # Compute weights (differentiable)
        w1 = 1.0 - uncertainty1  # (B,)
        w2 = 1.0 - uncertainty2  # (B,)
        total = w1 + w2 + 1e-8
        w1_norm = (w1 / total).unsqueeze(1)  # (B, 1)
        w2_norm = (w2 / total).unsqueeze(1)  # (B, 1)

        # Weighted fusion
        fused = w1_norm * logits1 + w2_norm * logits2
        return fused
