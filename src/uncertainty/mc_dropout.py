"""
Monte Carlo Dropout uncertainty estimation.

Performs T stochastic forward passes through a model with dropout
active at inference time. Computes:

- **Mean prediction**: averaged probabilities across all passes
- **Predictive entropy**: total uncertainty (aleatoric + epistemic)
- **Mutual information**: epistemic uncertainty only
- **Prediction variance**: spread of predictions

This implements the Bayesian approximation from Gal & Ghahramani (2016):
"Dropout as a Bayesian Approximation: Representing Model Uncertainty
in Deep Learning".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@dataclass
class UncertaintyResult:
    """Container for MC Dropout uncertainty outputs."""

    mean_probs: np.ndarray          # (num_classes,) averaged probabilities
    predictive_entropy: float       # Total uncertainty: H[y | x, D]
    mutual_information: float       # Epistemic uncertainty: MI[y, θ | x, D]
    prediction_variance: float      # Variance across MC samples
    all_probs: np.ndarray           # (T, num_classes) all stochastic outputs
    uncertainty_level: str          # "low" / "medium" / "high"


def mc_predict(
    model: torch.nn.Module,
    x: torch.Tensor,
    T: int = 50,
    apply_sigmoid: bool = True,
) -> UncertaintyResult:
    """Perform Monte Carlo Dropout inference.

    Parameters
    ----------
    model : nn.Module
        Model with ``enable_mc_dropout()`` method. Must have dropout
        layers that can be toggled to train mode.
    x : torch.Tensor
        Single input image, shape ``(1, C, H, W)``.
    T : int
        Number of stochastic forward passes.
    apply_sigmoid : bool
        If True, apply sigmoid to logits (for multi-label).
        If False, apply softmax (for multi-class).

    Returns
    -------
    UncertaintyResult
        Full uncertainty breakdown.
    """
    device = next(model.parameters()).device
    x = x.to(device)

    # Enable MC dropout (keeps dropout active during eval)
    model.enable_mc_dropout()

    all_probs = []

    with torch.no_grad():
        for t in range(T):
            logits = model(x)
            if apply_sigmoid:
                probs = torch.sigmoid(logits)
            else:
                probs = F.softmax(logits, dim=-1)
            all_probs.append(probs.cpu().numpy())

    # Restore standard eval mode
    model.disable_mc_dropout()

    # Stack: (T, batch_size, num_classes)
    all_probs = np.array(all_probs)  # (T, 1, C)
    all_probs = all_probs[:, 0, :]   # (T, C) — single image

    # Mean prediction
    mean_probs = np.mean(all_probs, axis=0)  # (C,)

    # Predictive entropy: H[y | x, D] = -Σ p̄ log p̄
    predictive_entropy = _compute_entropy(mean_probs)

    # Expected entropy: E_θ[H[y | x, θ]] = -(1/T) Σ_t Σ_c p_tc log p_tc
    expected_entropy = np.mean([
        _compute_entropy(all_probs[t]) for t in range(T)
    ])

    # Mutual information (epistemic uncertainty):
    # MI = H[y|x,D] - E_θ[H[y|x,θ]]
    mutual_information = max(0.0, predictive_entropy - expected_entropy)

    # Prediction variance (average per-class variance)
    prediction_variance = float(np.mean(np.var(all_probs, axis=0)))

    # Normalize entropy to [0, 1] for classification
    num_classes = mean_probs.shape[0]
    max_entropy = np.log(num_classes + 1e-10)
    normalized_entropy = predictive_entropy / (max_entropy + 1e-10)
    normalized_entropy = min(normalized_entropy, 1.0)

    # Classify uncertainty level
    uncertainty_level = classify_uncertainty(normalized_entropy)

    return UncertaintyResult(
        mean_probs=mean_probs,
        predictive_entropy=normalized_entropy,
        mutual_information=mutual_information,
        prediction_variance=prediction_variance,
        all_probs=all_probs,
        uncertainty_level=uncertainty_level,
    )


def mc_predict_batch(
    model: torch.nn.Module,
    batch: torch.Tensor,
    T: int = 50,
    apply_sigmoid: bool = True,
) -> list[UncertaintyResult]:
    """MC Dropout inference for a batch of images.

    Parameters
    ----------
    model : nn.Module
        Model with MC Dropout support.
    batch : torch.Tensor
        Batch of images, shape ``(B, C, H, W)``.
    T : int
        Number of stochastic forward passes.
    apply_sigmoid : bool
        Sigmoid vs softmax activation.

    Returns
    -------
    list[UncertaintyResult]
        One result per image in the batch.
    """
    device = next(model.parameters()).device
    batch = batch.to(device)
    batch_size = batch.shape[0]

    model.enable_mc_dropout()

    all_probs = []
    with torch.no_grad():
        for t in range(T):
            logits = model(batch)
            if apply_sigmoid:
                probs = torch.sigmoid(logits)
            else:
                probs = F.softmax(logits, dim=-1)
            all_probs.append(probs.cpu().numpy())

    model.disable_mc_dropout()

    # (T, B, C)
    all_probs = np.array(all_probs)

    results = []
    for i in range(batch_size):
        sample_probs = all_probs[:, i, :]  # (T, C)
        mean_probs = np.mean(sample_probs, axis=0)

        predictive_entropy = _compute_entropy(mean_probs)
        expected_entropy = np.mean([
            _compute_entropy(sample_probs[t]) for t in range(T)
        ])
        mutual_information = max(0.0, predictive_entropy - expected_entropy)
        prediction_variance = float(np.mean(np.var(sample_probs, axis=0)))

        num_classes = mean_probs.shape[0]
        max_entropy = np.log(num_classes + 1e-10)
        normalized_entropy = min(predictive_entropy / (max_entropy + 1e-10), 1.0)

        results.append(UncertaintyResult(
            mean_probs=mean_probs,
            predictive_entropy=normalized_entropy,
            mutual_information=mutual_information,
            prediction_variance=prediction_variance,
            all_probs=sample_probs,
            uncertainty_level=classify_uncertainty(normalized_entropy),
        ))

    return results


def classify_uncertainty(
    entropy: float,
    high_threshold: float = 0.7,
    medium_threshold: float = 0.4,
) -> str:
    """Map normalized entropy to a human-readable uncertainty level.

    Parameters
    ----------
    entropy : float
        Normalized predictive entropy in [0, 1].
    high_threshold : float
        Above this → "high".
    medium_threshold : float
        Above this → "medium".

    Returns
    -------
    str
        ``"low"`` / ``"medium"`` / ``"high"``
    """
    if entropy >= high_threshold:
        return "high"
    elif entropy >= medium_threshold:
        return "medium"
    else:
        return "low"


def _compute_entropy(probs: np.ndarray, eps: float = 1e-10) -> float:
    """Shannon entropy of a probability distribution.

    Parameters
    ----------
    probs : np.ndarray
        Probability vector (not necessarily summing to 1 for multi-label).

    Returns
    -------
    float
        Entropy value.
    """
    # Clip to avoid log(0)
    p = np.clip(probs, eps, 1.0 - eps)
    return float(-np.sum(p * np.log(p)))
