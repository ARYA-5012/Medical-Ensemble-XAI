"""
Pydantic schemas for the FastAPI inference API.

Defines request and response models for the prediction endpoints
with full validation and documentation.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(default="healthy", description="Service status")
    models_loaded: bool = Field(description="Whether both models are loaded")
    version: str = Field(default="0.1.0", description="API version")


class PredictionResponse(BaseModel):
    """Full prediction response with explainability and trust."""

    # ── Diagnosis ────────────────────────────────────────────────────
    predicted_class: int = Field(description="Predicted class index")
    predicted_class_name: Optional[str] = Field(
        default=None, description="Human-readable class name"
    )
    class_probabilities: Dict[str, float] = Field(
        description="Per-class probabilities"
    )

    # ── Confidence & Uncertainty ─────────────────────────────────────
    confidence: float = Field(
        description="Ensemble confidence (max fused probability)", ge=0, le=1
    )
    uncertainty_level: str = Field(
        description="Uncertainty classification: low / medium / high"
    )
    ensemble_uncertainty: float = Field(
        description="Numerical uncertainty value", ge=0, le=1
    )

    # ── Per-Model Details ────────────────────────────────────────────
    model1_weight: float = Field(
        description="Dynamic weight assigned to EfficientNetV2-M"
    )
    model2_weight: float = Field(
        description="Dynamic weight assigned to DenseNet-121"
    )
    model1_uncertainty: float = Field(
        description="EfficientNetV2-M uncertainty"
    )
    model2_uncertainty: float = Field(
        description="DenseNet-121 uncertainty"
    )

    # ── GSAS Trust ───────────────────────────────────────────────────
    gsas_score: float = Field(
        description="Grad-CAM Spatial Agreement Score", ge=0, le=1
    )
    gsas_trust_level: str = Field(
        description="Trust level based on GSAS: high / medium / low"
    )

    # ── Explainability ───────────────────────────────────────────────
    gradcam_overlay_url: Optional[str] = Field(
        default=None, description="URL to the Grad-CAM overlay image"
    )
    gradcam_model1_url: Optional[str] = Field(
        default=None, description="URL to Grad-CAM for EfficientNetV2"
    )
    gradcam_model2_url: Optional[str] = Field(
        default=None, description="URL to Grad-CAM for DenseNet-121"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "predicted_class": 1,
                "predicted_class_name": "Cardiomegaly",
                "class_probabilities": {
                    "Atelectasis": 0.12,
                    "Cardiomegaly": 0.92,
                    "Consolidation": 0.05,
                    "Edema": 0.08,
                    "Pleural Effusion": 0.15,
                },
                "confidence": 0.92,
                "uncertainty_level": "low",
                "ensemble_uncertainty": 0.15,
                "model1_weight": 0.58,
                "model2_weight": 0.42,
                "model1_uncertainty": 0.12,
                "model2_uncertainty": 0.18,
                "gsas_score": 0.78,
                "gsas_trust_level": "high",
                "gradcam_overlay_url": "/outputs/gradcam/overlay_001.png",
                "gradcam_model1_url": "/outputs/gradcam/m1_001.png",
                "gradcam_model2_url": "/outputs/gradcam/m2_001.png",
            }
        }


class XAIResponse(BaseModel):
    """Detailed explainability response."""

    # Grad-CAM
    gradcam_model1_url: str = Field(
        description="URL to EfficientNet Grad-CAM overlay"
    )
    gradcam_model2_url: str = Field(
        description="URL to DenseNet Grad-CAM overlay"
    )
    combined_overlay_url: str = Field(
        description="URL to combined Grad-CAM overlay"
    )

    # GSAS
    gsas_score: float = Field(description="GSAS score")
    gsas_trust_level: str = Field(description="GSAS trust level")
    gsas_raw_iou: float = Field(description="Raw IoU of heatmaps")
    heatmap1_coverage: float = Field(
        description="Fraction of image activated by Model 1"
    )
    heatmap2_coverage: float = Field(
        description="Fraction of image activated by Model 2"
    )

    # SHAP (optional, slower)
    shap_model1_url: Optional[str] = Field(
        default=None, description="URL to SHAP attribution for Model 1"
    )
    shap_model2_url: Optional[str] = Field(
        default=None, description="URL to SHAP attribution for Model 2"
    )
    shap_correlation: Optional[float] = Field(
        default=None,
        description="Pearson correlation between SHAP attributions",
    )


class BatchPredictionRequest(BaseModel):
    """Request for batch prediction via file paths."""

    image_paths: List[str] = Field(
        description="List of image file paths to predict"
    )
    include_xai: bool = Field(
        default=True, description="Whether to include XAI analysis"
    )
    mc_passes: int = Field(
        default=50, description="Number of MC Dropout forward passes"
    )


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""

    predictions: List[PredictionResponse] = Field(
        description="List of prediction results"
    )
    total_images: int = Field(description="Number of images processed")
    avg_confidence: float = Field(description="Average ensemble confidence")
    avg_gsas: float = Field(description="Average GSAS score")
    high_trust_ratio: float = Field(
        description="Fraction of predictions with high GSAS trust"
    )
