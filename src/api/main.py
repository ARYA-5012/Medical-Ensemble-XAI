"""
FastAPI application for the Medical Ensemble XAI system.

Endpoints:
    POST /predict     — Upload an image, get diagnosis + trust score
    POST /explain     — Get detailed XAI breakdown for an image
    GET  /health      — Service health check

The API serves Grad-CAM overlays as static files under /outputs/.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

from src.api.schemas import (
    PredictionResponse,
    XAIResponse,
    HealthResponse,
)

logger = logging.getLogger(__name__)

# ── App initialization ───────────────────────────────────────────────────────
app = FastAPI(
    title="Medical Ensemble XAI API",
    description=(
        "Uncertainty-Aware Ensemble Learning with Cross-Model "
        "Explainability Consensus for Medical Image Diagnosis. "
        "Combines EfficientNetV2-M + DenseNet-121 with MC Dropout "
        "uncertainty and a novel GSAS trust metric."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global inference pipeline (loaded on startup) ────────────────────────────
_pipeline = None


@app.on_event("startup")
async def startup():
    """Load models on application startup."""
    global _pipeline

    from src.api.inference import InferencePipeline

    config_path = os.environ.get("CONFIG_PATH", "configs/default.yaml")
    model1_ckpt = os.environ.get("MODEL1_CHECKPOINT", None)
    model2_ckpt = os.environ.get("MODEL2_CHECKPOINT", None)
    device = os.environ.get("DEVICE", "cpu")

    try:
        _pipeline = InferencePipeline(
            config_path=config_path,
            model1_checkpoint=model1_ckpt,
            model2_checkpoint=model2_ckpt,
            device=device,
        )
        logger.info("Inference pipeline loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load inference pipeline: {e}")
        _pipeline = None

    # Mount static files for Grad-CAM outputs
    output_dir = Path("outputs/gradcam")
    output_dir.mkdir(parents=True, exist_ok=True)
    app.mount(
        "/outputs",
        StaticFiles(directory="outputs"),
        name="outputs",
    )


def _get_pipeline():
    """Get the inference pipeline, raising 503 if not loaded."""
    if _pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Check server logs.",
        )
    return _pipeline


# ── Endpoints ────────────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check if the service is healthy and models are loaded."""
    pipeline = _pipeline
    models_loaded = pipeline is not None and pipeline.is_ready

    return HealthResponse(
        status="healthy" if models_loaded else "degraded",
        models_loaded=models_loaded,
        version="0.1.0",
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(
    file: UploadFile = File(..., description="Medical image (PNG/JPG/DICOM)"),
    include_xai: bool = Query(
        default=True,
        description="Include Grad-CAM and GSAS analysis",
    ),
    mc_passes: int = Query(
        default=50,
        description="Number of MC Dropout forward passes (higher = more accurate uncertainty)",
        ge=5,
        le=200,
    ),
):
    """Upload a medical image and receive a diagnosis with explainability.

    Returns:
    - **Diagnosis**: predicted class and probabilities
    - **Confidence**: ensemble confidence score
    - **Uncertainty**: MC Dropout uncertainty level (low/medium/high)
    - **GSAS Trust**: spatial agreement between models' attention maps
    - **Grad-CAM**: URLs to visualization overlays
    """
    pipeline = _get_pipeline()

    # Validate file type
    valid_types = (".png", ".jpg", ".jpeg", ".bmp", ".dcm", ".dicom")
    if not any(file.filename.lower().endswith(ext) for ext in valid_types):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Supported: {valid_types}",
        )

    # Save uploaded file temporarily
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = pipeline.predict(
            image_path=tmp_path,
            include_xai=include_xai,
            mc_passes=mc_passes,
        )
        return result
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up temp file
        os.unlink(tmp_path)


@app.post("/explain", response_model=XAIResponse, tags=["Explainability"])
async def explain(
    file: UploadFile = File(..., description="Medical image"),
    target_class: Optional[int] = Query(
        default=None,
        description="Class to explain (defaults to predicted class)",
    ),
):
    """Get detailed explainability analysis for an image.

    Returns Grad-CAM overlays for both models, GSAS metrics,
    and optionally SHAP attributions.
    """
    pipeline = _get_pipeline()

    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Run prediction with XAI enabled
        pred = pipeline.predict(tmp_path, include_xai=True)

        return XAIResponse(
            gradcam_model1_url=pred.gradcam_model1_url or "",
            gradcam_model2_url=pred.gradcam_model2_url or "",
            combined_overlay_url=pred.gradcam_overlay_url or "",
            gsas_score=pred.gsas_score,
            gsas_trust_level=pred.gsas_trust_level,
            gsas_raw_iou=pred.gsas_score,  # Approximation for API
            heatmap1_coverage=0.0,  # Would need full GSASResult
            heatmap2_coverage=0.0,
        )
    except Exception as e:
        logger.error(f"Explanation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Catch-all exception handler."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check logs for details."},
    )


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
