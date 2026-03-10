"""
MC Dropout EfficientNetV2-M for medical image classification.

Wraps ``torchvision.models.efficientnet_v2_m`` with a custom
classifier head that includes persistent dropout layers for
Monte Carlo uncertainty estimation at inference time.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torchvision.models as models

logger = logging.getLogger(__name__)


class MCDropoutEfficientNet(nn.Module):
    """EfficientNetV2-M with MC Dropout for uncertainty estimation.

    Architecture
    ------------
    1. Pretrained EfficientNetV2-M backbone (features)
    2. Adaptive average pool → flatten
    3. Dropout(p) → Linear(1280, 512) → ReLU → BatchNorm
    4. Dropout(p) → Linear(512, num_classes)

    MC Dropout keeps dropout active during inference for stochastic
    forward passes, enabling Bayesian approximation of predictive
    uncertainty.

    Parameters
    ----------
    num_classes : int
        Number of output classes (diseases).
    dropout_rate : float
        Dropout probability in the classifier head.
    pretrained : bool
        Load ImageNet-pretrained weights.
    freeze_backbone : bool
        If True, freeze backbone parameters (for initial fine-tuning).
    """

    def __init__(
        self,
        num_classes: int = 5,
        dropout_rate: float = 0.3,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()

        # Load pretrained backbone
        weights = models.EfficientNet_V2_M_Weights.IMAGENET1K_V1 if pretrained else None
        base_model = models.efficientnet_v2_m(weights=weights)

        # Extract features (everything except the classifier)
        self.features = base_model.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # Get feature dimension
        self.feature_dim = 1280  # EfficientNetV2-M output channels

        # Custom classifier head with MC Dropout
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, num_classes),
        )

        # Optionally freeze backbone
        if freeze_backbone:
            self._freeze_backbone()

        # Track MC dropout state
        self._mc_dropout_enabled = False

        logger.info(
            f"MCDropoutEfficientNet: num_classes={num_classes}, "
            f"dropout={dropout_rate}, pretrained={pretrained}, "
            f"frozen={freeze_backbone}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input images, shape ``(B, 3, H, W)``.

        Returns
        -------
        torch.Tensor
            Logits, shape ``(B, num_classes)``.
        """
        features = self.features(x)
        pooled = self.avgpool(features)
        pooled = torch.flatten(pooled, 1)
        logits = self.classifier(pooled)
        return logits

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature maps from the last convolutional layer.

        Used for Grad-CAM computation.

        Parameters
        ----------
        x : torch.Tensor
            Input images.

        Returns
        -------
        torch.Tensor
            Feature maps from the backbone.
        """
        return self.features(x)

    def get_target_layer(self) -> nn.Module:
        """Return the target layer for Grad-CAM.

        Returns the last block of the EfficientNet features.
        """
        return self.features[-1]

    def enable_mc_dropout(self) -> None:
        """Enable dropout during inference for MC sampling.

        Sets all Dropout layers to training mode while keeping
        BatchNorm in eval mode.
        """
        self._mc_dropout_enabled = True
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.train()

    def disable_mc_dropout(self) -> None:
        """Disable MC dropout (return to standard inference)."""
        self._mc_dropout_enabled = False
        self.eval()

    def _freeze_backbone(self) -> None:
        """Freeze all backbone (feature extractor) parameters."""
        for param in self.features.parameters():
            param.requires_grad = False
        logger.info("Backbone frozen — only classifier head is trainable.")

    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone parameters for full fine-tuning."""
        for param in self.features.parameters():
            param.requires_grad = True
        logger.info("Backbone unfrozen — all parameters are trainable.")

    def get_num_trainable_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
