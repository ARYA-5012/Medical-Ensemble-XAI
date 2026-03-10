"""
MC Dropout DenseNet-121 for medical image classification.

Wraps ``torchvision.models.densenet121`` with a custom classifier head
that includes persistent dropout for Monte Carlo uncertainty estimation.

DenseNet-121 is widely used in medical imaging (CheXpert, CheXNet) due
to its dense connectivity, which encourages feature reuse and reduces
the number of parameters.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

logger = logging.getLogger(__name__)


class MCDropoutDenseNet(nn.Module):
    """DenseNet-121 with MC Dropout for uncertainty estimation.

    Architecture
    ------------
    1. Pretrained DenseNet-121 backbone (features)
    2. ReLU → Adaptive average pool → flatten
    3. Dropout(p) → Linear(1024, 512) → ReLU → BatchNorm
    4. Dropout(p) → Linear(512, num_classes)

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    dropout_rate : float
        Dropout probability.
    pretrained : bool
        Load ImageNet pretrained weights.
    freeze_backbone : bool
        Freeze feature extractor.
    """

    def __init__(
        self,
        num_classes: int = 5,
        dropout_rate: float = 0.3,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()

        # Load pretrained DenseNet-121
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        base_model = models.densenet121(weights=weights)

        # DenseNet features
        self.features = base_model.features

        # Feature dimension
        self.feature_dim = 1024  # DenseNet-121 output channels

        # Custom classifier with MC Dropout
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

        self._mc_dropout_enabled = False

        logger.info(
            f"MCDropoutDenseNet: num_classes={num_classes}, "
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
        out = F.relu(features, inplace=True)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        logits = self.classifier(out)
        return logits

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature maps from the last convolutional layer."""
        return self.features(x)

    def get_target_layer(self) -> nn.Module:
        """Return the target layer for Grad-CAM.

        For DenseNet-121, this is the last DenseBlock + transition.
        """
        return self.features.denseblock4

    def enable_mc_dropout(self) -> None:
        """Enable dropout during inference for MC sampling."""
        self._mc_dropout_enabled = True
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.train()

    def disable_mc_dropout(self) -> None:
        """Disable MC dropout (return to standard inference)."""
        self._mc_dropout_enabled = False
        self.eval()

    def _freeze_backbone(self) -> None:
        """Freeze all backbone parameters."""
        for param in self.features.parameters():
            param.requires_grad = False
        logger.info("DenseNet backbone frozen.")

    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone parameters for full fine-tuning."""
        for param in self.features.parameters():
            param.requires_grad = True
        logger.info("DenseNet backbone unfrozen.")

    def get_num_trainable_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
