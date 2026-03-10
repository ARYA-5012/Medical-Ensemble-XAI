"""
Medical image preprocessing utilities.

Handles DICOM/PNG loading, CLAHE contrast enhancement, and
normalization using ImageNet statistics.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ── ImageNet normalisation stats ─────────────────────────────────────────────
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image(path: str | Path, target_size: int = 384) -> np.ndarray:
    """Load a medical image (PNG/JPG/DICOM) and return as RGB numpy array.

    Parameters
    ----------
    path : str | Path
        Path to the image file.
    target_size : int
        Resize to ``(target_size, target_size)``.

    Returns
    -------
    np.ndarray
        RGB image with shape ``(H, W, 3)`` and dtype ``uint8``.
    """
    path = Path(path)

    if path.suffix.lower() in (".dcm", ".dicom"):
        image = _load_dicom(path)
    else:
        image = _load_standard(path)

    # Ensure 3-channel RGB
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    # Resize
    image = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)
    return image


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

    This is crucial for medical images where subtle intensity differences
    carry diagnostic information.

    Parameters
    ----------
    image : np.ndarray
        RGB image, ``uint8``.
    clip_limit : float
        CLAHE clip limit.
    tile_grid_size : int
        CLAHE grid size.

    Returns
    -------
    np.ndarray
        Enhanced RGB image, ``uint8``.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(tile_grid_size, tile_grid_size),
    )
    l_enhanced = clahe.apply(l_channel)

    lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)


def normalize(
    image: np.ndarray,
    mean: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Normalize an image to [0, 1] then apply ImageNet mean/std.

    Parameters
    ----------
    image : np.ndarray
        RGB image, ``uint8``.
    mean, std : np.ndarray | None
        Per-channel mean and std.  Defaults to ImageNet stats.

    Returns
    -------
    np.ndarray
        Normalized ``float32`` image.
    """
    mean = mean if mean is not None else IMAGENET_MEAN
    std = std if std is not None else IMAGENET_STD

    img = image.astype(np.float32) / 255.0
    img = (img - mean) / std
    return img


def preprocess_image(
    path: str | Path,
    target_size: int = 384,
    use_clahe: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Full preprocessing pipeline: load → CLAHE → normalize.

    Parameters
    ----------
    path : str | Path
        Path to a medical image file.
    target_size : int
        Resize dimension.
    use_clahe : bool
        Whether to apply CLAHE.
    clahe_clip_limit : float
        CLAHE clip limit.
    clahe_tile_grid_size : int
        CLAHE tile grid size.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(preprocessed_image, original_rgb_image)`` where preprocessed is
        ``float32`` and original is ``uint8``.
    """
    image = load_image(path, target_size)
    original = image.copy()

    if use_clahe:
        image = apply_clahe(image, clahe_clip_limit, clahe_tile_grid_size)

    preprocessed = normalize(image)
    return preprocessed, original


# ── Private helpers ──────────────────────────────────────────────────────────

def _load_dicom(path: Path) -> np.ndarray:
    """Load a DICOM file and return pixel data as uint8 RGB."""
    try:
        import pydicom
    except ImportError:
        raise ImportError(
            "pydicom is required for DICOM support. "
            "Install it with: pip install pydicom"
        )

    ds = pydicom.dcmread(str(path))
    pixel_array = ds.pixel_array.astype(np.float32)

    # Normalize to 0-255
    pixel_array = (
        (pixel_array - pixel_array.min())
        / (pixel_array.max() - pixel_array.min() + 1e-8)
        * 255
    ).astype(np.uint8)

    # DICOM is usually grayscale
    if pixel_array.ndim == 2:
        pixel_array = cv2.cvtColor(pixel_array, cv2.COLOR_GRAY2RGB)

    return pixel_array


def _load_standard(path: Path) -> np.ndarray:
    """Load a standard image (PNG/JPG/BMP) as RGB uint8."""
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)
