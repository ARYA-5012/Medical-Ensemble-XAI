"""
Production inference pipeline.

Loads both trained models, runs MC Dropout uncertainty estimation,
performs uncertainty-weighted ensemble fusion, generates Grad-CAM
heatmaps, and computes the GSAS trust score — all in a single
pipeline call.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

from src.data.preprocessing import preprocess_image
from src.models.efficientnet import MCDropoutEfficientNet
from src.models.densenet import MCDropoutDenseNet
from src.models.ensemble import UncertaintyWeightedEnsemble, EnsemblePrediction
from src.uncertainty.mc_dropout import mc_predict
from src.xai.gradcam import generate_gradcam, overlay_gradcam, save_gradcam
from src.xai.gsas import compute_gsas, GSASResult
from src.api.schemas import PredictionResponse

logger = logging.getLogger(__name__)


class InferencePipeline:
    """End-to-end inference: image → prediction + XAI + trust.

    Parameters
    ----------
    config_path : str | Path
        Path to YAML configuration.
    model1_checkpoint : str | Path
        Path to EfficientNetV2-M checkpoint (.ckpt or .pt).
    model2_checkpoint : str | Path
        Path to DenseNet-121 checkpoint.
    device : str
        ``"cuda"`` or ``"cpu"``.
    output_dir : str | Path
        Directory for saving Grad-CAM overlays.
    """

    def __init__(
        self,
        config_path: str | Path = "configs/default.yaml",
        model1_checkpoint: Optional[str | Path] = None,
        model2_checkpoint: Optional[str | Path] = None,
        device: str = "cpu",
        output_dir: str | Path = "outputs/gradcam",
    ) -> None:
        # Load config
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.device = torch.device(device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        num_classes = self.config["data"]["num_classes"]
        class_names = self.config["data"].get("label_cols", [])

        # Initialize models
        self.model1 = MCDropoutEfficientNet(
            num_classes=num_classes,
            dropout_rate=self.config["model"]["efficientnet"]["dropout_rate"],
            pretrained=False,
        ).to(self.device)

        self.model2 = MCDropoutDenseNet(
            num_classes=num_classes,
            dropout_rate=self.config["model"]["densenet"]["dropout_rate"],
            pretrained=False,
        ).to(self.device)

        # Load checkpoints if provided
        if model1_checkpoint:
            self._load_checkpoint(self.model1, model1_checkpoint, "EfficientNetV2")
        if model2_checkpoint:
            self._load_checkpoint(self.model2, model2_checkpoint, "DenseNet-121")

        self.model1.eval()
        self.model2.eval()

        # Ensemble
        self.ensemble = UncertaintyWeightedEnsemble(
            num_classes=num_classes,
            uncertainty_threshold_high=self.config["uncertainty"]["uncertainty_threshold_high"],
            uncertainty_threshold_medium=self.config["uncertainty"]["uncertainty_threshold_medium"],
            class_names=class_names,
        )

        # GSAS config
        self.gsas_config = self.config.get("gsas", {})

        self.image_size = self.config["preprocessing"]["image_size"]
        self.mc_passes = self.config["uncertainty"]["mc_forward_passes"]
        self.class_names = class_names

        logger.info(
            f"InferencePipeline initialized: device={device}, "
            f"num_classes={num_classes}, MC_T={self.mc_passes}"
        )

    def predict(
        self,
        image_path: str | Path,
        include_xai: bool = True,
        mc_passes: Optional[int] = None,
    ) -> PredictionResponse:
        """Run full inference pipeline on a single image.

        Parameters
        ----------
        image_path : str | Path
            Path to the medical image.
        include_xai : bool
            Whether to generate Grad-CAM overlays and GSAS.
        mc_passes : int | None
            Override default MC passes.

        Returns
        -------
        PredictionResponse
            Complete prediction with XAI and trust scores.
        """
        T = mc_passes or self.mc_passes

        # ── Step 1: Preprocess ────────────────────────────────────────
        preprocessed, original = preprocess_image(
            image_path,
            target_size=self.image_size,
            use_clahe=self.config["preprocessing"].get("apply_clahe", True),
        )

        # Convert to tensor: (H, W, C) → (1, C, H, W)
        input_tensor = torch.from_numpy(
            preprocessed.transpose(2, 0, 1)
        ).unsqueeze(0).to(self.device)

        # ── Step 2: MC Dropout Uncertainty ────────────────────────────
        unc1 = mc_predict(self.model1, input_tensor, T=T)
        unc2 = mc_predict(self.model2, input_tensor, T=T)

        # ── Step 3: Ensemble Fusion ───────────────────────────────────
        prediction = self.ensemble.fuse(
            unc1.mean_probs, unc2.mean_probs,
            unc1.predictive_entropy, unc2.predictive_entropy,
        )

        # ── Step 4: XAI (Grad-CAM + GSAS) ────────────────────────────
        gsas_score = 0.0
        gsas_trust = "unknown"
        cam1_url = None
        cam2_url = None
        overlay_url = None

        if include_xai:
            gsas_result, cam1_url, cam2_url = self._run_xai(
                input_tensor, original, prediction, unc1, unc2,
            )
            gsas_score = gsas_result.gsas_score
            gsas_trust = gsas_result.trust_level

        # ── Step 5: Build response ────────────────────────────────────
        class_probs = {}
        for i, name in enumerate(self.class_names):
            class_probs[name] = float(prediction.fused_probabilities[i])

        return PredictionResponse(
            predicted_class=prediction.predicted_class,
            predicted_class_name=prediction.predicted_class_name,
            class_probabilities=class_probs,
            confidence=prediction.confidence,
            uncertainty_level=prediction.uncertainty_level,
            ensemble_uncertainty=prediction.ensemble_uncertainty,
            model1_weight=prediction.model1_weight,
            model2_weight=prediction.model2_weight,
            model1_uncertainty=prediction.model1_uncertainty,
            model2_uncertainty=prediction.model2_uncertainty,
            gsas_score=gsas_score,
            gsas_trust_level=gsas_trust,
            gradcam_overlay_url=overlay_url,
            gradcam_model1_url=cam1_url,
            gradcam_model2_url=cam2_url,
        )

    def _run_xai(
        self,
        input_tensor: torch.Tensor,
        original_image: np.ndarray,
        prediction: EnsemblePrediction,
        unc1,
        unc2,
    ) -> tuple:
        """Generate Grad-CAM heatmaps and compute GSAS."""
        uid = uuid.uuid4().hex[:8]
        target_class = prediction.predicted_class

        # Grad-CAM for both models
        heatmap1 = generate_gradcam(
            self.model1, input_tensor,
            self.model1.get_target_layer(),
            target_class=target_class,
        )
        heatmap2 = generate_gradcam(
            self.model2, input_tensor,
            self.model2.get_target_layer(),
            target_class=target_class,
        )

        # Overlays
        overlay1 = overlay_gradcam(original_image, heatmap1)
        overlay2 = overlay_gradcam(original_image, heatmap2)

        # Save
        cam1_path = self.output_dir / f"m1_{uid}.png"
        cam2_path = self.output_dir / f"m2_{uid}.png"
        save_gradcam(overlay1, cam1_path, heatmap1)
        save_gradcam(overlay2, cam2_path, heatmap2)

        # GSAS
        gsas_result = compute_gsas(
            heatmap1, heatmap2,
            confidence1=prediction.confidence,
            confidence2=prediction.confidence,
            uncertainty1=unc1.predictive_entropy,
            uncertainty2=unc2.predictive_entropy,
            binarize_threshold=self.gsas_config.get("binarize_threshold", 0.5),
            smoothing_sigma=self.gsas_config.get("smoothing_sigma", 1.0),
            high_trust_threshold=self.gsas_config.get("high_trust", 0.7),
            medium_trust_threshold=self.gsas_config.get("medium_trust", 0.4),
        )

        return (
            gsas_result,
            f"/outputs/gradcam/m1_{uid}.png",
            f"/outputs/gradcam/m2_{uid}.png",
        )

    def _load_checkpoint(
        self, model: torch.nn.Module, path: str | Path, name: str,
    ) -> None:
        """Load pretrained weights from a checkpoint file."""
        path = Path(path)
        if not path.exists():
            logger.warning(f"Checkpoint not found: {path}")
            return

        checkpoint = torch.load(path, map_location=self.device)

        # Handle Lightning checkpoint format
        if "state_dict" in checkpoint:
            state_dict = {}
            for key, value in checkpoint["state_dict"].items():
                # Remove "model." prefix from Lightning checkpoints
                new_key = key.replace("model.", "", 1)
                state_dict[new_key] = value
            model.load_state_dict(state_dict, strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)

        logger.info(f"Loaded {name} checkpoint from {path}")

    @property
    def is_ready(self) -> bool:
        """Check if both models are loaded and ready."""
        try:
            # Quick forward pass with dummy data
            dummy = torch.randn(1, 3, 32, 32).to(self.device)
            self.model1(dummy)
            self.model2(dummy)
            return True
        except Exception:
            return False
