"""Unit tests for the Uncertainty-Weighted Ensemble."""

import numpy as np
import pytest
import torch

from src.models.ensemble import UncertaintyWeightedEnsemble, EnsemblePrediction


class TestEnsembleWeights:
    """Test dynamic weight computation."""

    def setup_method(self):
        self.ensemble = UncertaintyWeightedEnsemble(num_classes=5)

    def test_equal_uncertainty_equal_weights(self):
        """Equal uncertainty → equal weights (50/50 split)."""
        w1, w2 = self.ensemble.compute_weights(0.3, 0.3)
        assert w1 == pytest.approx(0.5, abs=0.01)
        assert w2 == pytest.approx(0.5, abs=0.01)

    def test_weights_sum_to_one(self):
        """Weights should always sum to 1."""
        for u1, u2 in [(0.1, 0.9), (0.5, 0.5), (0.0, 1.0), (0.3, 0.7)]:
            w1, w2 = self.ensemble.compute_weights(u1, u2)
            assert w1 + w2 == pytest.approx(1.0, abs=0.01)

    def test_certain_model_dominates(self):
        """Model with much lower uncertainty should get more weight."""
        w1, w2 = self.ensemble.compute_weights(0.1, 0.9)
        assert w1 > w2  # Model 1 is more certain → higher weight
        assert w1 > 0.7  # Substantially higher

    def test_zero_uncertainty_maximum_weight(self):
        """Model with zero uncertainty gets maximum weight."""
        w1, w2 = self.ensemble.compute_weights(0.0, 0.5)
        assert w1 > w2


class TestEnsembleFusion:
    """Test probability fusion."""

    def setup_method(self):
        self.ensemble = UncertaintyWeightedEnsemble(
            num_classes=3,
            class_names=["A", "B", "C"],
        )

    def test_fusion_shape(self):
        """Fused probabilities should have correct shape."""
        probs1 = np.array([0.1, 0.7, 0.2])
        probs2 = np.array([0.2, 0.6, 0.2])
        result = self.ensemble.fuse(probs1, probs2, 0.2, 0.3)
        assert result.fused_probabilities.shape == (3,)

    def test_fusion_class_name(self):
        """Should return correct class name."""
        probs1 = np.array([0.1, 0.8, 0.1])
        probs2 = np.array([0.1, 0.7, 0.2])
        result = self.ensemble.fuse(probs1, probs2, 0.2, 0.3)
        assert result.predicted_class == 1
        assert result.predicted_class_name == "B"

    def test_uncertainty_classification(self):
        """Check uncertainty level classification."""
        probs = np.array([0.5, 0.3, 0.2])
        result = self.ensemble.fuse(probs, probs, 0.8, 0.8)
        assert result.uncertainty_level == "high"

        result = self.ensemble.fuse(probs, probs, 0.1, 0.1)
        assert result.uncertainty_level == "low"

    def test_fuse_batch(self):
        """Batch fusion should return correct number of results."""
        probs1 = np.random.rand(10, 3)
        probs2 = np.random.rand(10, 3)
        unc1 = np.random.rand(10) * 0.5
        unc2 = np.random.rand(10) * 0.5

        results = self.ensemble.fuse_batch(probs1, probs2, unc1, unc2)
        assert len(results) == 10
        assert all(isinstance(r, EnsemblePrediction) for r in results)


class TestEnsembleForward:
    """Test PyTorch forward pass (differentiable)."""

    def test_forward_shape(self):
        """Forward should return correct tensor shape."""
        ensemble = UncertaintyWeightedEnsemble(num_classes=5)
        logits1 = torch.randn(4, 5)
        logits2 = torch.randn(4, 5)
        unc1 = torch.rand(4)
        unc2 = torch.rand(4)

        fused = ensemble(logits1, logits2, unc1, unc2)
        assert fused.shape == (4, 5)

    def test_forward_differentiable(self):
        """Forward should be differentiable for training."""
        ensemble = UncertaintyWeightedEnsemble(num_classes=3)
        logits1 = torch.randn(2, 3, requires_grad=True)
        logits2 = torch.randn(2, 3, requires_grad=True)
        unc1 = torch.tensor([0.2, 0.3])
        unc2 = torch.tensor([0.4, 0.1])

        fused = ensemble(logits1, logits2, unc1, unc2)
        loss = fused.sum()
        loss.backward()

        assert logits1.grad is not None
        assert logits2.grad is not None
