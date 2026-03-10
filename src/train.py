"""
PyTorch Lightning training module for medical image ensemble.

Supports training EfficientNetV2-M and DenseNet-121 individually
with class-weighted BCE loss, cosine annealing scheduler, and
automatic backbone unfreezing after warmup epochs.

Usage:
    python -m src.train --model efficientnet --config configs/default.yaml
    python -m src.train --model densenet --config configs/default.yaml
    python -m src.train --model both --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, ReduceLROnPlateau
from torchmetrics import AUROC, F1Score

from src.models.efficientnet import MCDropoutEfficientNet
from src.models.densenet import MCDropoutDenseNet

logger = logging.getLogger(__name__)


class MedicalImageClassifier(pl.LightningModule):
    """PyTorch Lightning module for training a single model.

    Parameters
    ----------
    model_name : str
        ``"efficientnet"`` or ``"densenet"``.
    num_classes : int
        Number of disease classes.
    learning_rate : float
        Initial learning rate.
    weight_decay : float
        AdamW weight decay.
    dropout_rate : float
        MC dropout rate in the classifier.
    freeze_backbone_epochs : int
        Number of epochs to freeze backbone before unfreezing.
    scheduler : str
        ``"cosine_warm_restarts"`` or ``"reduce_on_plateau"``.
    scheduler_params : dict | None
        Extra scheduler parameters.
    class_weights : torch.Tensor | None
        Per-class weights for BCE loss (to handle class imbalance).
    """

    def __init__(
        self,
        model_name: str = "efficientnet",
        num_classes: int = 5,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        dropout_rate: float = 0.3,
        freeze_backbone_epochs: int = 5,
        scheduler: str = "cosine_warm_restarts",
        scheduler_params: Optional[Dict] = None,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        # Build model
        if model_name == "efficientnet":
            self.model = MCDropoutEfficientNet(
                num_classes=num_classes,
                dropout_rate=dropout_rate,
                pretrained=True,
                freeze_backbone=True,
            )
        elif model_name == "densenet":
            self.model = MCDropoutDenseNet(
                num_classes=num_classes,
                dropout_rate=dropout_rate,
                pretrained=True,
                freeze_backbone=True,
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")

        self.model_name = model_name
        self.freeze_backbone_epochs = freeze_backbone_epochs

        # Loss (multi-label BCE with optional class weights)
        if class_weights is not None:
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)
        else:
            self.criterion = nn.BCEWithLogitsLoss()

        # Metrics
        self.train_auc = AUROC(task="multilabel", num_labels=num_classes)
        self.val_auc = AUROC(task="multilabel", num_labels=num_classes)
        self.val_f1 = F1Score(task="multilabel", num_labels=num_classes, average="macro")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def training_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        images = batch["image"]
        labels = batch["labels"]

        logits = self(images)
        loss = self.criterion(logits, labels)

        # Metrics
        probs = torch.sigmoid(logits)
        self.train_auc.update(probs, labels.int())

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def on_train_epoch_end(self) -> None:
        auc = self.train_auc.compute()
        self.log("train_auc", auc, prog_bar=True)
        self.train_auc.reset()

        # Unfreeze backbone after warmup
        if self.current_epoch == self.freeze_backbone_epochs:
            self.model.unfreeze_backbone()
            logger.info(
                f"Epoch {self.current_epoch}: Backbone unfrozen for "
                f"{self.model_name}"
            )

    def validation_step(self, batch: Dict, batch_idx: int) -> None:
        images = batch["image"]
        labels = batch["labels"]

        logits = self(images)
        loss = self.criterion(logits, labels)
        probs = torch.sigmoid(logits)

        self.val_auc.update(probs, labels.int())
        self.val_f1.update(probs, labels.int())

        self.log("val_loss", loss, prog_bar=True, on_epoch=True)

    def on_validation_epoch_end(self) -> None:
        auc = self.val_auc.compute()
        f1 = self.val_f1.compute()
        self.log("val_auc", auc, prog_bar=True)
        self.log("val_f1", f1, prog_bar=True)
        self.val_auc.reset()
        self.val_f1.reset()

    def configure_optimizers(self):
        optimizer = AdamW(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )

        if self.hparams.scheduler == "cosine_warm_restarts":
            params = self.hparams.scheduler_params or {}
            scheduler = CosineAnnealingWarmRestarts(
                optimizer,
                T_0=params.get("T_0", 10),
                T_mult=params.get("T_mult", 2),
                eta_min=params.get("eta_min", 1e-7),
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                },
            }
        elif self.hparams.scheduler == "reduce_on_plateau":
            scheduler = ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=3,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val_auc",
                    "interval": "epoch",
                },
            }
        else:
            return optimizer


def train_model(config: dict, model_name: str) -> None:
    """Train a single model using config settings.

    Parameters
    ----------
    config : dict
        Loaded YAML configuration.
    model_name : str
        ``"efficientnet"`` or ``"densenet"``.
    """
    from src.data.dataset import get_dataloaders, get_chexpert_dataloaders

    # Data
    data_cfg = config["data"]

    # Use CheXpert-specific loader if dataset is CheXpert
    if data_cfg.get("dataset_name") == "chexpert" and "train_csv" in data_cfg:
        train_loader, val_loader, _ = get_chexpert_dataloaders(
            train_csv=data_cfg["train_csv"],
            valid_csv=data_cfg["valid_csv"],
            image_dir=data_cfg["data_dir"],
            label_cols=data_cfg["label_cols"],
            image_col=data_cfg.get("image_col", "Path"),
            batch_size=config["training"]["batch_size"],
            image_size=config["preprocessing"]["image_size"],
            use_clahe=config["preprocessing"].get("apply_clahe", True),
            uncertainty_policy=data_cfg.get("uncertainty_policy", "ones"),
            frontal_only=data_cfg.get("frontal_only", True),
            train_val_split=data_cfg.get("train_split", 0.9),
            num_workers=data_cfg.get("num_workers", 4),
            config=config.get("augmentation"),
        )
    else:
        train_loader, val_loader, _ = get_dataloaders(
            csv_path=data_cfg.get("label_csv", data_cfg.get("train_csv")),
            image_dir=data_cfg["data_dir"],
            label_cols=data_cfg["label_cols"],
            image_col=data_cfg.get("image_col", "Path"),
            batch_size=config["training"]["batch_size"],
            image_size=config["preprocessing"]["image_size"],
            use_clahe=config["preprocessing"].get("apply_clahe", True),
            uncertainty_policy=data_cfg.get("uncertainty_policy", "ones"),
            train_split=data_cfg.get("train_split", 0.8),
            val_split=data_cfg.get("val_split", 0.1),
            num_workers=data_cfg.get("num_workers", 4),
            config=config.get("augmentation"),
            frontal_only=data_cfg.get("frontal_only", False),
        )

    # Model config
    model_cfg = config["model"][model_name]
    training_cfg = config["training"]

    # Lightning module
    classifier = MedicalImageClassifier(
        model_name=model_name,
        num_classes=data_cfg["num_classes"],
        learning_rate=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
        dropout_rate=model_cfg["dropout_rate"],
        freeze_backbone_epochs=model_cfg["freeze_backbone_epochs"],
        scheduler=training_cfg["scheduler"],
        scheduler_params=training_cfg.get("scheduler_params"),
    )

    # Callbacks
    callbacks = [
        pl.callbacks.ModelCheckpoint(
            dirpath=f"checkpoints/{model_name}",
            filename=f"{model_name}-{{epoch:02d}}-{{val_auc:.4f}}",
            monitor="val_auc",
            mode="max",
            save_top_k=3,
        ),
        pl.callbacks.EarlyStopping(
            monitor=training_cfg["early_stopping"]["monitor"],
            patience=training_cfg["early_stopping"]["patience"],
            mode=training_cfg["early_stopping"]["mode"],
        ),
        pl.callbacks.LearningRateMonitor(logging_interval="epoch"),
    ]

    # Trainer
    trainer = pl.Trainer(
        max_epochs=training_cfg["max_epochs"],
        accelerator="auto",
        devices="auto",
        precision=training_cfg.get("precision", 16),
        accumulate_grad_batches=training_cfg.get("accumulate_grad_batches", 1),
        gradient_clip_val=training_cfg.get("gradient_clip_val", 1.0),
        callbacks=callbacks,
        log_every_n_steps=10,
    )

    logger.info(f"Starting training: {model_name}")
    trainer.fit(classifier, train_loader, val_loader)
    logger.info(f"Training complete: {model_name}")


def main():
    parser = argparse.ArgumentParser(
        description="Train medical image classification models"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["efficientnet", "densenet", "both"],
        default="efficientnet",
        help="Which model to train",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.model == "both":
        train_model(config, "efficientnet")
        train_model(config, "densenet")
    else:
        train_model(config, args.model)


if __name__ == "__main__":
    main()
