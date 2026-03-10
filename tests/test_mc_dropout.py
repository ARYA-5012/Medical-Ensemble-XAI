"""Unit tests for Monte Carlo Dropout uncertainty estimation."""

import numpy as np
import pytest
import torch
import torch.nn as nn


class SimpleMCModel(nn.Module):
    """Tiny model with dropout for testing MC inference."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(8, num_classes),
        )
        self._mc_dropout_enabled = False

    def forward(self, x):
        f = self.features(x)
        f = torch.flatten(f, 1)
        return self.classifier(f)

    def enable_mc_dropout(self):
        self._mc_dropout_enabled = True
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    def disable_mc_dropout(self):
        self._mc_dropout_enabled = False
        self.eval()


class TestMCDropout:
    """Test MC Dropout inference."""

    def setup_method(self):
        self.model = SimpleMCModel(num_classes=3)
        self.model.eval()
        self.dummy_input = torch.randn(1, 3, 32, 32)

    def test_mc_predict_output_shape(self):
        """mc_predict should return correct shapes."""
        from src.uncertainty.mc_dropout import mc_predict

        result = mc_predict(self.model, self.dummy_input, T=10)
        assert result.mean_probs.shape == (3,)
        assert result.all_probs.shape == (10, 3)

    def test_entropy_non_negative(self):
        """Predictive entropy should be non-negative."""
        from src.uncertainty.mc_dropout import mc_predict

        result = mc_predict(self.model, self.dummy_input, T=10)
        assert result.predictive_entropy >= 0

    def test_entropy_bounded(self):
        """Normalized entropy should be in [0, 1]."""
        from src.uncertainty.mc_dropout import mc_predict

        result = mc_predict(self.model, self.dummy_input, T=20)
        assert 0.0 <= result.predictive_entropy <= 1.0

    def test_mc_dropout_is_stochastic(self):
        """MC Dropout should produce different outputs across passes."""
        from src.uncertainty.mc_dropout import mc_predict

        result = mc_predict(self.model, self.dummy_input, T=20)

        # Check that not all predictions are identical
        variance_per_class = np.var(result.all_probs, axis=0)
        assert np.any(variance_per_class > 1e-6), (
            "MC Dropout predictions are identical — dropout is not active"
        )

    def test_mutual_information_non_negative(self):
        """Mutual information should be >= 0."""
        from src.uncertainty.mc_dropout import mc_predict

        result = mc_predict(self.model, self.dummy_input, T=20)
        assert result.mutual_information >= 0

    def test_uncertainty_classification(self):
        """classify_uncertainty should return valid labels."""
        from src.uncertainty.mc_dropout import classify_uncertainty

        assert classify_uncertainty(0.1) == "low"
        assert classify_uncertainty(0.5) == "medium"
        assert classify_uncertainty(0.8) == "high"

    def test_mc_predict_batch(self):
        """Batch MC prediction should return one result per image."""
        from src.uncertainty.mc_dropout import mc_predict_batch

        batch = torch.randn(4, 3, 32, 32)
        results = mc_predict_batch(self.model, batch, T=5)
        assert len(results) == 4
        assert all(r.mean_probs.shape == (3,) for r in results)
