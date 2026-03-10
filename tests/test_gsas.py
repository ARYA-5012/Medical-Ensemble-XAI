"""Unit tests for the GSAS (Grad-CAM Spatial Agreement Score) metric."""

import numpy as np
import pytest

from src.xai.gsas import compute_gsas, compute_gsas_statistics, GSASResult


class TestGSAS:
    """Test suite for the novel GSAS metric."""

    def test_perfect_overlap(self):
        """Identical heatmaps → IoU = 1.0."""
        heatmap = np.random.rand(224, 224).astype(np.float32)
        result = compute_gsas(
            heatmap, heatmap,
            confidence1=0.9, confidence2=0.9,
            uncertainty1=0.1, uncertainty2=0.1,
            smoothing_sigma=0.0,
        )
        assert result.raw_iou == pytest.approx(1.0, abs=0.05)
        assert result.gsas_score > 0.7
        assert result.trust_level == "high"

    def test_no_overlap(self):
        """Non-overlapping heatmaps → IoU ≈ 0."""
        heatmap1 = np.zeros((224, 224), dtype=np.float32)
        heatmap2 = np.zeros((224, 224), dtype=np.float32)

        # Model 1 attends top-left
        heatmap1[:112, :112] = 1.0
        # Model 2 attends bottom-right
        heatmap2[112:, 112:] = 1.0

        result = compute_gsas(
            heatmap1, heatmap2,
            confidence1=0.9, confidence2=0.9,
            uncertainty1=0.1, uncertainty2=0.1,
            smoothing_sigma=0.0,
        )
        assert result.raw_iou == pytest.approx(0.0, abs=0.05)
        assert result.gsas_score < 0.4
        assert result.trust_level == "low"

    def test_partial_overlap(self):
        """Partially overlapping heatmaps → 0 < IoU < 1."""
        heatmap1 = np.zeros((224, 224), dtype=np.float32)
        heatmap2 = np.zeros((224, 224), dtype=np.float32)

        heatmap1[:150, :150] = 1.0
        heatmap2[74:, 74:] = 1.0

        result = compute_gsas(
            heatmap1, heatmap2,
            confidence1=0.8, confidence2=0.8,
            uncertainty1=0.2, uncertainty2=0.2,
            smoothing_sigma=0.0,
        )
        assert 0.0 < result.raw_iou < 1.0

    def test_high_uncertainty_penalizes_score(self):
        """High uncertainty should reduce the weighted GSAS score."""
        heatmap = np.random.rand(224, 224).astype(np.float32)

        # Low uncertainty
        result_low_unc = compute_gsas(
            heatmap, heatmap,
            confidence1=0.9, confidence2=0.9,
            uncertainty1=0.1, uncertainty2=0.1,
            smoothing_sigma=0.0,
        )

        # High uncertainty
        result_high_unc = compute_gsas(
            heatmap, heatmap,
            confidence1=0.9, confidence2=0.9,
            uncertainty1=0.8, uncertainty2=0.8,
            smoothing_sigma=0.0,
        )

        # Same IoU, but high uncertainty → lower weighted score
        assert result_high_unc.gsas_score < result_low_unc.gsas_score

    def test_low_confidence_penalizes_score(self):
        """Low confidence should reduce the weighted GSAS score."""
        heatmap = np.random.rand(224, 224).astype(np.float32)

        result_high_conf = compute_gsas(
            heatmap, heatmap,
            confidence1=0.95, confidence2=0.95,
            uncertainty1=0.1, uncertainty2=0.1,
            smoothing_sigma=0.0,
        )
        result_low_conf = compute_gsas(
            heatmap, heatmap,
            confidence1=0.3, confidence2=0.3,
            uncertainty1=0.1, uncertainty2=0.1,
            smoothing_sigma=0.0,
        )
        assert result_low_conf.gsas_score < result_high_conf.gsas_score

    def test_empty_heatmaps(self):
        """Both empty heatmaps → should not crash, IoU = 1 (agree on nothing)."""
        heatmap = np.zeros((224, 224), dtype=np.float32)
        result = compute_gsas(heatmap, heatmap, smoothing_sigma=0.0)
        assert isinstance(result, GSASResult)

    def test_different_sizes(self):
        """Heatmaps of different sizes → should auto-resize."""
        h1 = np.random.rand(100, 100).astype(np.float32)
        h2 = np.random.rand(200, 200).astype(np.float32)
        result = compute_gsas(h1, h2, smoothing_sigma=0.0)
        assert isinstance(result, GSASResult)

    def test_trust_thresholds(self):
        """Verify custom trust thresholds work."""
        heatmap = np.ones((10, 10), dtype=np.float32)
        result = compute_gsas(
            heatmap, heatmap,
            confidence1=0.5, confidence2=0.5,
            uncertainty1=0.0, uncertainty2=0.0,
            high_trust_threshold=0.9,
            medium_trust_threshold=0.6,
            smoothing_sigma=0.0,
        )
        # IoU=1.0, confidence=0.5, uncertainty=0 → weighted=0.5 < 0.6 → low
        assert result.trust_level == "low"


class TestGSASStatistics:
    """Test dataset-level GSAS statistics."""

    def test_basic_statistics(self):
        """Verify statistics computation."""
        results = [
            GSASResult(
                raw_iou=0.8, weighted_score=0.75, gsas_score=0.75,
                trust_level="high", heatmap1_coverage=0.3,
                heatmap2_coverage=0.4, intersection_area=100.0,
                union_area=200.0, confidence=0.9, uncertainty=0.1,
            ),
            GSASResult(
                raw_iou=0.3, weighted_score=0.2, gsas_score=0.2,
                trust_level="low", heatmap1_coverage=0.5,
                heatmap2_coverage=0.2, intersection_area=50.0,
                union_area=300.0, confidence=0.6, uncertainty=0.5,
            ),
        ]
        stats = compute_gsas_statistics(results)
        assert stats["total_samples"] == 2
        assert stats["mean_gsas"] == pytest.approx(0.475, abs=0.01)
        assert stats["trust_distribution"]["high"] == pytest.approx(0.5)
        assert stats["trust_distribution"]["low"] == pytest.approx(0.5)
