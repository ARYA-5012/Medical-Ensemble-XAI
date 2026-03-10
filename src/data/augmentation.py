"""
Medical-specific image augmentations using Albumentations.

Provides separate transform pipelines for training, validation, and
testing.  Training augmentations are carefully tuned for medical images:
conservative rotations, no vertical flips (anatomically invalid for
chest X-rays), and elastic deformations to simulate tissue variability.
"""

from __future__ import annotations

from typing import Dict, Any, Optional

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np


def get_train_transforms(
    image_size: int = 384,
    mean: tuple = (0.485, 0.456, 0.406),
    std: tuple = (0.229, 0.224, 0.225),
    rotation_limit: int = 15,
    brightness_limit: float = 0.15,
    contrast_limit: float = 0.15,
    horizontal_flip_prob: float = 0.5,
    elastic_alpha: float = 50.0,
    elastic_sigma: float = 5.0,
    elastic_prob: float = 0.2,
    coarse_dropout_max_holes: int = 8,
    coarse_dropout_max_h: int = 32,
    coarse_dropout_max_w: int = 32,
    coarse_dropout_prob: float = 0.3,
) -> A.Compose:
    """Build training augmentation pipeline.

    Parameters
    ----------
    image_size : int
        Target image dimension (square).
    mean, std : tuple
        Normalisation statistics.
    rotation_limit : int
        Max degree rotation (±).
    brightness_limit, contrast_limit : float
        Random brightness/contrast range.
    horizontal_flip_prob : float
        Probability of horizontal flip.
    elastic_alpha, elastic_sigma, elastic_prob : float
        Elastic deformation parameters.
    coarse_dropout_max_holes, coarse_dropout_max_h, coarse_dropout_max_w : int
        CoarseDropout sizing.
    coarse_dropout_prob : float
        CoarseDropout probability.

    Returns
    -------
    A.Compose
        Albumentations composed pipeline.
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=horizontal_flip_prob),
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.1,
            rotate_limit=rotation_limit,
            border_mode=0,
            p=0.5,
        ),
        A.RandomBrightnessContrast(
            brightness_limit=brightness_limit,
            contrast_limit=contrast_limit,
            p=0.5,
        ),
        A.ElasticTransform(
            alpha=elastic_alpha,
            sigma=elastic_sigma,
            p=elastic_prob,
        ),
        A.GaussNoise(var_limit=(5.0, 25.0), p=0.2),
        A.GaussianBlur(blur_limit=(3, 5), p=0.1),
        A.CoarseDropout(
            max_holes=coarse_dropout_max_holes,
            max_height=coarse_dropout_max_h,
            max_width=coarse_dropout_max_w,
            fill_value=0,
            p=coarse_dropout_prob,
        ),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])


def get_val_transforms(
    image_size: int = 384,
    mean: tuple = (0.485, 0.456, 0.406),
    std: tuple = (0.229, 0.224, 0.225),
) -> A.Compose:
    """Build validation / test augmentation pipeline (deterministic).

    Only resize and normalize — no stochastic augmentations.
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])


# Alias
get_test_transforms = get_val_transforms


def get_transforms(
    split: str,
    config: Optional[Dict[str, Any]] = None,
) -> A.Compose:
    """Factory function that returns the right transforms for a split.

    Parameters
    ----------
    split : str
        One of ``"train"``, ``"val"``, ``"test"``.
    config : dict | None
        Optional config dict with augmentation params (from YAML).

    Returns
    -------
    A.Compose
    """
    config = config or {}
    image_size = config.get("image_size", 384)
    mean = tuple(config.get("mean", [0.485, 0.456, 0.406]))
    std = tuple(config.get("std", [0.229, 0.224, 0.225]))

    if split == "train":
        aug_cfg = config.get("augmentation", {})
        return get_train_transforms(
            image_size=image_size,
            mean=mean,
            std=std,
            rotation_limit=aug_cfg.get("rotation_limit", 15),
            brightness_limit=aug_cfg.get("brightness_limit", 0.15),
            contrast_limit=aug_cfg.get("contrast_limit", 0.15),
            horizontal_flip_prob=aug_cfg.get("horizontal_flip_prob", 0.5),
            elastic_alpha=aug_cfg.get("elastic_transform", {}).get("alpha", 50.0),
            elastic_sigma=aug_cfg.get("elastic_transform", {}).get("sigma", 5.0),
            elastic_prob=aug_cfg.get("elastic_transform", {}).get("prob", 0.2),
            coarse_dropout_max_holes=aug_cfg.get("coarse_dropout", {}).get("max_holes", 8),
            coarse_dropout_max_h=aug_cfg.get("coarse_dropout", {}).get("max_height", 32),
            coarse_dropout_max_w=aug_cfg.get("coarse_dropout", {}).get("max_width", 32),
            coarse_dropout_prob=aug_cfg.get("coarse_dropout", {}).get("prob", 0.3),
        )
    else:
        return get_val_transforms(image_size=image_size, mean=mean, std=std)
