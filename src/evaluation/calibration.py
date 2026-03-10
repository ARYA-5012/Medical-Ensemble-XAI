"""
Model calibration analysis and reliability diagrams.

A well-calibrated model predicts probabilities that match observed
frequencies. Temperature scaling is the simplest and most effective
post-hoc calibration method (Guo et al., ICML 2017).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS

logger = logging.getLogger(__name__)


def reliability_diagram(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 15,
    title: str = "Reliability Diagram",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Generate a reliability (calibration) diagram.

    A perfectly calibrated model would have all bars on the diagonal.
    Bars above the diagonal indicate under-confidence; below
    indicates over-confidence.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth (binary), shape ``(N,)`` or flattened.
    y_pred : np.ndarray
        Predicted probabilities, shape ``(N,)`` or flattened.
    n_bins : int
        Number of calibration bins.
    title : str
        Plot title.
    save_path : str | Path | None
        If provided, saves the figure.

    Returns
    -------
    plt.Figure
    """
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2

    accuracies = []
    confidences = []
    counts = []

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (y_pred >= lo) & (y_pred < hi)
        count = np.sum(mask)
        counts.append(count)

        if count > 0:
            accuracies.append(np.mean(y_true[mask]))
            confidences.append(np.mean(y_pred[mask]))
        else:
            accuracies.append(0)
            confidences.append(0)

    accuracies = np.array(accuracies)
    confidences = np.array(confidences)
    counts = np.array(counts)

    # Compute ECE for the title
    total = np.sum(counts)
    ece = np.sum((counts / (total + 1e-10)) * np.abs(accuracies - confidences))

    # ── Plot ──────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8, 8), gridspec_kw={"height_ratios": [3, 1]}
    )

    # Reliability diagram
    ax1.bar(
        bin_centers, accuracies, width=1.0 / n_bins,
        edgecolor="black", alpha=0.7, color="#4C72B0", label="Accuracy",
    )
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect calibration")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel("Mean Predicted Confidence", fontsize=12)
    ax1.set_ylabel("Fraction of Positives", fontsize=12)
    ax1.set_title(f"{title}  (ECE = {ece:.4f})", fontsize=14)
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)

    # Histogram of predictions
    ax2.bar(
        bin_centers, counts, width=1.0 / n_bins,
        edgecolor="black", alpha=0.7, color="#DD8452",
    )
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Mean Predicted Confidence", fontsize=12)
    ax2.set_ylabel("Count", fontsize=12)
    ax2.set_title("Prediction Distribution", fontsize=12)
    ax2.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Reliability diagram saved to {save_path}")

    return fig


class TemperatureScaling(nn.Module):
    """Temperature scaling for post-hoc calibration.

    Learns a single scalar ``T > 0`` such that
    ``calibrated_logits = logits / T`` produces better-calibrated
    probabilities.

    Reference:
        Guo et al., "On Calibration of Modern Neural Networks",
        ICML 2017.

    Parameters
    ----------
    initial_temperature : float
        Starting temperature value.
    """

    def __init__(self, initial_temperature: float = 1.5) -> None:
        super().__init__()
        self.temperature = nn.Parameter(
            torch.ones(1) * initial_temperature
        )

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale logits by the learned temperature."""
        return logits / self.temperature

    def fit(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        lr: float = 0.01,
        max_iter: int = 50,
    ) -> float:
        """Learn the optimal temperature on the validation set.

        Parameters
        ----------
        logits : torch.Tensor
            Validation logits, shape ``(N, C)``.
        labels : torch.Tensor
            Ground truth, shape ``(N, C)`` for multi-label.
        lr : float
            Learning rate for L-BFGS.
        max_iter : int
            Max L-BFGS iterations.

        Returns
        -------
        float
            Learned temperature value.
        """
        criterion = nn.BCEWithLogitsLoss()
        optimizer = LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            scaled_logits = self.forward(logits)
            loss = criterion(scaled_logits, labels)
            loss.backward()
            return loss

        optimizer.step(closure)

        learned_temp = self.temperature.item()
        logger.info(f"Temperature scaling: T = {learned_temp:.4f}")
        return learned_temp


class CalibrationAnalyzer:
    """Full calibration analysis pipeline.

    Generates reliability diagrams, computes ECE, and optionally
    applies temperature scaling.

    Parameters
    ----------
    class_names : list[str] | None
        Disease class names.
    n_bins : int
        Number of calibration bins.
    """

    def __init__(
        self,
        class_names: Optional[list[str]] = None,
        n_bins: int = 15,
    ) -> None:
        self.class_names = class_names
        self.n_bins = n_bins
        self.temperature_scaler: Optional[TemperatureScaling] = None

    def analyze(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        output_dir: Optional[str | Path] = None,
    ) -> dict:
        """Run full calibration analysis.

        Parameters
        ----------
        y_true : np.ndarray
            Ground truth, ``(N, C)``.
        y_pred : np.ndarray
            Predicted probabilities, ``(N, C)``.
        output_dir : str | Path | None
            Directory to save reliability diagrams.

        Returns
        -------
        dict
            ECE and per-class calibration stats.
        """
        from src.evaluation.metrics import compute_ece

        results = {}
        num_classes = y_true.shape[1]

        # Overall ECE
        results["ece_overall"] = compute_ece(y_true, y_pred, self.n_bins)

        # Per-class ECE and reliability diagrams
        for i in range(num_classes):
            name = self.class_names[i] if self.class_names else f"class_{i}"
            results[f"ece_{name}"] = compute_ece(
                y_true[:, i], y_pred[:, i], self.n_bins,
            )

            if output_dir:
                save_path = Path(output_dir) / f"reliability_{name}.png"
                reliability_diagram(
                    y_true[:, i], y_pred[:, i],
                    n_bins=self.n_bins,
                    title=f"Reliability Diagram — {name}",
                    save_path=save_path,
                )

        # Overall reliability diagram
        if output_dir:
            save_path = Path(output_dir) / "reliability_overall.png"
            reliability_diagram(
                y_true, y_pred,
                n_bins=self.n_bins,
                title="Overall Reliability Diagram",
                save_path=save_path,
            )

        logger.info(f"Calibration analysis: ECE = {results['ece_overall']:.4f}")
        return results

    def apply_temperature_scaling(
        self,
        val_logits: torch.Tensor,
        val_labels: torch.Tensor,
    ) -> TemperatureScaling:
        """Learn and store temperature scaling on validation data.

        Parameters
        ----------
        val_logits : torch.Tensor
            Validation-set logits.
        val_labels : torch.Tensor
            Validation-set labels.

        Returns
        -------
        TemperatureScaling
            Fitted scaler.
        """
        self.temperature_scaler = TemperatureScaling()
        self.temperature_scaler.fit(val_logits, val_labels)
        return self.temperature_scaler
