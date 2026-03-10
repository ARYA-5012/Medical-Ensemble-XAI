"""
SHAP explainability for cross-model comparison.

Uses ``shap.GradientExplainer`` to compute SHAP values for both
models, enabling cross-model feature attribution comparison that
complements the spatial Grad-CAM analysis.

SHAP provides pixel-level additive attributions:
    f(x) = E[f(x)] + Σ φ_i

This module generates per-model SHAP summaries and comparative
visualisations showing where models agree/disagree on feature
importance.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """SHAP-based explainability for medical image models.

    Uses ``shap.GradientExplainer`` which is efficient for deep
    neural networks and doesn't require hundreds of forward passes
    like KernelExplainer.

    Parameters
    ----------
    model : nn.Module
        The model to explain.
    background_data : torch.Tensor
        Background dataset for SHAP (typically ~50–100 images from
        the training set). Shape ``(N, C, H, W)``.
    model_name : str
        Human-readable name (e.g., "EfficientNetV2-M").
    """

    def __init__(
        self,
        model: nn.Module,
        background_data: torch.Tensor,
        model_name: str = "Model",
    ) -> None:
        self.model = model
        self.background_data = background_data
        self.model_name = model_name
        self._explainer = None

    def _get_explainer(self):
        """Lazy-initialise the SHAP GradientExplainer."""
        if self._explainer is None:
            try:
                import shap
                self._explainer = shap.GradientExplainer(
                    self.model,
                    self.background_data.to(next(self.model.parameters()).device),
                )
            except ImportError:
                raise ImportError(
                    "shap is required. Install with: pip install shap"
                )
        return self._explainer

    def explain(
        self,
        input_tensor: torch.Tensor,
        ranked_outputs: int = 1,
    ) -> np.ndarray:
        """Compute SHAP values for an input image.

        Parameters
        ----------
        input_tensor : torch.Tensor
            Preprocessed input, shape ``(1, C, H, W)``.
        ranked_outputs : int
            Number of top classes to explain.

        Returns
        -------
        np.ndarray
            SHAP values, shape ``(1, C, H, W)`` for the top class.
        """
        device = next(self.model.parameters()).device
        input_tensor = input_tensor.to(device)

        explainer = self._get_explainer()
        shap_values = explainer.shap_values(
            input_tensor,
            ranked_outputs=ranked_outputs,
        )

        # shap_values is a list (one per output class)
        # Take the first (top) class
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        return shap_values.cpu().numpy() if isinstance(shap_values, torch.Tensor) else shap_values

    def get_attribution_map(
        self,
        input_tensor: torch.Tensor,
    ) -> np.ndarray:
        """Get a single-channel attribution map (mean across channels).

        Parameters
        ----------
        input_tensor : torch.Tensor
            Preprocessed input, shape ``(1, C, H, W)``.

        Returns
        -------
        np.ndarray
            Attribution map, shape ``(H, W)``, values in [0, 1].
        """
        shap_values = self.explain(input_tensor)

        # Mean absolute SHAP across channels: (1, C, H, W) → (H, W)
        attribution = np.mean(np.abs(shap_values[0]), axis=0)

        # Normalize to [0, 1]
        a_min, a_max = attribution.min(), attribution.max()
        if a_max - a_min > 1e-8:
            attribution = (attribution - a_min) / (a_max - a_min)

        return attribution

    def plot_attribution(
        self,
        input_tensor: torch.Tensor,
        original_image: np.ndarray,
        save_path: Optional[str | Path] = None,
    ) -> plt.Figure:
        """Generate a SHAP attribution visualization.

        Parameters
        ----------
        input_tensor : torch.Tensor
            Preprocessed input, ``(1, C, H, W)``.
        original_image : np.ndarray
            Original RGB image, ``uint8``.
        save_path : str | Path | None
            If provided, save the figure.

        Returns
        -------
        plt.Figure
        """
        attribution = self.get_attribution_map(input_tensor)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Original
        axes[0].imshow(original_image)
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        # SHAP attribution
        im = axes[1].imshow(attribution, cmap="hot")
        axes[1].set_title(f"SHAP Attribution ({self.model_name})")
        axes[1].axis("off")
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        # Overlay
        axes[2].imshow(original_image)
        axes[2].imshow(attribution, cmap="hot", alpha=0.5)
        axes[2].set_title("Overlay")
        axes[2].axis("off")

        plt.suptitle(f"SHAP Explanation — {self.model_name}", fontsize=14)
        plt.tight_layout()

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"SHAP attribution saved to {save_path}")

        return fig


def compare_shap_attributions(
    explainer1: SHAPExplainer,
    explainer2: SHAPExplainer,
    input_tensor: torch.Tensor,
    original_image: np.ndarray,
    save_path: Optional[str | Path] = None,
) -> tuple[plt.Figure, float]:
    """Compare SHAP attributions between two models.

    Generates a side-by-side comparison and computes the
    correlation between attribution maps.

    Parameters
    ----------
    explainer1, explainer2 : SHAPExplainer
        SHAP explainers for the two models.
    input_tensor : torch.Tensor
        Same preprocessed input for both models.
    original_image : np.ndarray
        Original RGB image.
    save_path : str | Path | None
        If provided, save the figure.

    Returns
    -------
    tuple[plt.Figure, float]
        Comparison figure and Pearson correlation between attributions.
    """
    attr1 = explainer1.get_attribution_map(input_tensor)
    attr2 = explainer2.get_attribution_map(input_tensor)

    # Compute correlation
    correlation = float(np.corrcoef(attr1.flatten(), attr2.flatten())[0, 1])

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # Original
    axes[0].imshow(original_image)
    axes[0].set_title("Original")
    axes[0].axis("off")

    # Model 1 attribution
    axes[1].imshow(attr1, cmap="hot")
    axes[1].set_title(f"{explainer1.model_name}")
    axes[1].axis("off")

    # Model 2 attribution
    axes[2].imshow(attr2, cmap="hot")
    axes[2].set_title(f"{explainer2.model_name}")
    axes[2].axis("off")

    # Difference map
    diff = np.abs(attr1 - attr2)
    im = axes[3].imshow(diff, cmap="coolwarm")
    axes[3].set_title(f"Disagreement (r={correlation:.3f})")
    axes[3].axis("off")
    plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

    plt.suptitle("Cross-Model SHAP Comparison", fontsize=14)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Cross-model SHAP comparison saved to {save_path}")

    return fig, correlation
