"""
Grad-CAM visualization for medical image models.

Wrapper around ``pytorch_grad_cam`` that generates and overlays
Grad-CAM heatmaps for both EfficientNetV2 and DenseNet models.
Grad-CAM highlights the regions of an image that most influenced
the model's prediction — critical for clinical trust.

Reference:
    Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
    via Gradient-based Localization", ICCV 2017.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import (
    ClassifierOutputTarget,
    BinaryClassifierOutputTarget,
)

logger = logging.getLogger(__name__)


def generate_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module,
    target_class: Optional[int] = None,
    is_multi_label: bool = True,
) -> np.ndarray:
    """Generate a Grad-CAM heatmap for a given model and input.

    Parameters
    ----------
    model : nn.Module
        Trained model.
    input_tensor : torch.Tensor
        Preprocessed input image, shape ``(1, C, H, W)``.
    target_layer : nn.Module
        The convolutional layer to compute Grad-CAM on.
        Use ``model.get_target_layer()`` for our models.
    target_class : int | None
        Class index to explain. If None, explains the predicted class.
    is_multi_label : bool
        If True, uses ``BinaryClassifierOutputTarget``; otherwise
        uses ``ClassifierOutputTarget``.

    Returns
    -------
    np.ndarray
        Heatmap of shape ``(H, W)`` with values in [0, 1].
    """
    device = next(model.parameters()).device
    input_tensor = input_tensor.to(device)

    # Build target
    if target_class is not None:
        if is_multi_label:
            targets = [BinaryClassifierOutputTarget(target_class)]
        else:
            targets = [ClassifierOutputTarget(target_class)]
    else:
        targets = None  # Grad-CAM auto-selects highest-scoring class

    # Create Grad-CAM
    cam = GradCAM(model=model, target_layers=[target_layer])

    # Generate heatmap
    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=targets,
    )

    # Output shape: (batch, H, W) → take first sample
    heatmap = grayscale_cam[0]

    return heatmap


def overlay_gradcam(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Overlay Grad-CAM heatmap on the original image.

    Parameters
    ----------
    original_image : np.ndarray
        Original RGB image, ``uint8``, shape ``(H, W, 3)``.
    heatmap : np.ndarray
        Grad-CAM heatmap, shape ``(H, W)``, values in [0, 1].
    alpha : float
        Blending factor (0 = only image, 1 = only heatmap).
    colormap : int
        OpenCV colormap for the heatmap.

    Returns
    -------
    np.ndarray
        Blended image, ``uint8``, shape ``(H, W, 3)``.
    """
    # Resize heatmap to match image
    h, w = original_image.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))

    # Normalize image to [0, 1] for show_cam_on_image
    img_float = original_image.astype(np.float32) / 255.0

    # Create overlay
    overlay = show_cam_on_image(
        img_float,
        heatmap_resized,
        use_rgb=True,
        image_weight=1.0 - alpha,
    )

    return overlay


def generate_and_overlay(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: np.ndarray,
    target_layer: nn.Module,
    target_class: Optional[int] = None,
    is_multi_label: bool = True,
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate Grad-CAM and overlay in one step.

    Parameters
    ----------
    model : nn.Module
        Trained model.
    input_tensor : torch.Tensor
        Preprocessed input, ``(1, C, H, W)``.
    original_image : np.ndarray
        Original RGB image for overlay, ``uint8``.
    target_layer : nn.Module
        Conv layer for Grad-CAM.
    target_class : int | None
        Class to explain.
    is_multi_label : bool
        Multi-label or multi-class.
    alpha : float
        Overlay blending factor.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(heatmap, overlay)`` where heatmap is ``(H, W)`` float
        and overlay is ``(H, W, 3)`` uint8.
    """
    heatmap = generate_gradcam(
        model, input_tensor, target_layer,
        target_class=target_class, is_multi_label=is_multi_label,
    )
    overlay = overlay_gradcam(original_image, heatmap, alpha=alpha)
    return heatmap, overlay


def save_gradcam(
    overlay: np.ndarray,
    save_path: str | Path,
    heatmap: Optional[np.ndarray] = None,
) -> None:
    """Save Grad-CAM overlay (and optionally raw heatmap) to disk.

    Parameters
    ----------
    overlay : np.ndarray
        Blended overlay image, RGB uint8.
    save_path : str | Path
        Output path (e.g., ``outputs/gradcam/overlay.png``).
    heatmap : np.ndarray | None
        If provided, also saves raw heatmap as a grayscale image.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert RGB → BGR for OpenCV
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(save_path), overlay_bgr)
    logger.info(f"Grad-CAM overlay saved to {save_path}")

    if heatmap is not None:
        heatmap_path = save_path.parent / f"{save_path.stem}_heatmap.png"
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        cv2.imwrite(str(heatmap_path), heatmap_uint8)
        logger.info(f"Raw heatmap saved to {heatmap_path}")
