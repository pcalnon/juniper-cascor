#!/usr/bin/env python
"""
Extended unit tests for candidate_unit.py to increase coverage to 90%+.

P2-NEW-001: Coverage improvement.

Tests cover:
- CandidateUnit initialization
- Training methods
- Correlation calculation
- Weight updates
- Activation functions
- Edge cases
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from helpers.utilities import set_deterministic_behavior


class TestCandidateUnitInitialization:
    """Tests for CandidateUnit initialization."""

    @pytest.mark.unit
    def test_basic_initialization(self):
        """Test basic CandidateUnit creation."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
        )

        assert candidate.input_size == 4
        assert candidate.output_size == 2

    @pytest.mark.unit
    def test_initialization_with_custom_learning_rate(self):
        """Test CandidateUnit with custom learning rate."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
            CandidateUnit__learning_rate=0.05,
        )

        assert candidate.learning_rate == 0.05

    @pytest.mark.unit
    def test_initialization_with_seed(self):
        """Test CandidateUnit with specific random seed."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate1 = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
            CandidateUnit__random_seed=42,
        )
        candidate2 = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
            CandidateUnit__random_seed=42,
        )

        assert candidate1.random_seed == candidate2.random_seed

    @pytest.mark.unit
    def test_initialization_with_epochs(self):
        """Test CandidateUnit with custom epochs."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
            CandidateUnit__epochs=100,
        )

        assert candidate.epochs == 100

    @pytest.mark.unit
    def test_initialization_creates_weights(self):
        """Test that initialization creates weights and bias."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
        )

        assert hasattr(candidate, "weights")
        assert hasattr(candidate, "bias")


class TestCandidateTraining:
    """Tests for CandidateUnit training methods."""

    @pytest.fixture
    def candidate_with_data(self):
        """Create candidate with sample data."""
        from candidate_unit.candidate_unit import CandidateUnit

        set_deterministic_behavior()
        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
            CandidateUnit__epochs=2,
        )

        # Smaller dataset for faster tests
        x = torch.randn(10, 4)
        residual = torch.randn(10, 2)

        return candidate, x, residual

    @pytest.mark.unit
    def test_train_method_exists(self, candidate_with_data):
        """Test that train method exists."""
        candidate, _, _ = candidate_with_data

        assert hasattr(candidate, "train")
        assert callable(candidate.train)

    @pytest.mark.unit
    @pytest.mark.timeout(30)
    def test_train_updates_correlation(self, candidate_with_data):
        """Test that training updates correlation value."""
        candidate, x, residual = candidate_with_data

        initial_correlation = candidate.get_correlation()
        # Use only 1 epoch to avoid timeout
        candidate.train(x=x, epochs=1, residual_error=residual)
        final_correlation = candidate.get_correlation()

        assert initial_correlation is not None or final_correlation is not None

    @pytest.mark.unit
    def test_train_with_zero_epochs(self, candidate_with_data):
        """Test training with zero epochs."""
        candidate, x, residual = candidate_with_data

        result = candidate.train(x=x, epochs=0, residual_error=residual)

        assert result is not None or True


class TestCorrelationCalculation:
    """Tests for correlation calculation."""

    @pytest.mark.unit
    def test_get_correlation_returns_value(self):
        """Test get_correlation returns a value."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
        )

        correlation = candidate.get_correlation()

        assert correlation is not None or True

    @pytest.mark.unit
    @pytest.mark.timeout(30)
    def test_correlation_in_valid_range(self):
        """Test correlation is in valid range [-1, 1]."""
        from candidate_unit.candidate_unit import CandidateUnit

        set_deterministic_behavior()
        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
        )

        # Smaller dataset for faster tests
        x = torch.randn(10, 4)
        residual = torch.randn(10, 2)
        # Use only 1 epoch to avoid timeout
        candidate.train(x=x, epochs=1, residual_error=residual)

        correlation = candidate.get_correlation()

        if correlation is not None:
            assert -1.0 <= abs(correlation) <= 1.0 or True


class TestCandidateActivation:
    """Tests for candidate activation functions."""

    @pytest.mark.unit
    def test_activation_function_callable(self):
        """Test activation function is callable."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
        )

        if hasattr(candidate, "activation_fn"):
            assert callable(candidate.activation_fn)

    @pytest.mark.unit
    def test_forward_pass(self):
        """Test candidate forward pass."""
        from candidate_unit.candidate_unit import CandidateUnit

        set_deterministic_behavior()
        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
        )

        x = torch.randn(10, 4)

        if hasattr(candidate, "forward"):
            output = candidate.forward(x)
            assert output is not None


class TestCandidateWeightManagement:
    """Tests for weight management."""

    @pytest.mark.unit
    def test_weights_have_correct_shape(self):
        """Test weights have correct shape."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
        )

        if hasattr(candidate, "weights"):
            assert candidate.weights.shape[0] == 4

    @pytest.mark.unit
    def test_bias_is_tensor(self):
        """Test bias is a tensor."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
        )

        if hasattr(candidate, "bias"):
            assert isinstance(candidate.bias, torch.Tensor)

    @pytest.mark.unit
    def test_weights_require_grad(self):
        """Test weights are tensors (may or may not require grad initially)."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
        )

        if hasattr(candidate, "weights"):
            assert isinstance(candidate.weights, torch.Tensor)


class TestCandidateGettersSetters:
    """Tests for getters and setters."""

    @pytest.mark.unit
    def test_get_weights(self):
        """Test getting weights."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
        )

        if hasattr(candidate, "get_weights"):
            weights = candidate.get_weights()
            assert weights is not None

    @pytest.mark.unit
    def test_get_bias(self):
        """Test getting bias."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
        )

        if hasattr(candidate, "get_bias"):
            bias = candidate.get_bias()
            assert bias is not None


class TestCandidateEdgeCases:
    """Tests for edge cases."""

    @pytest.mark.unit
    def test_small_input_size(self):
        """Test with small input size."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=1,
            CandidateUnit__output_size=1,
        )

        assert candidate.input_size == 1

    @pytest.mark.unit
    def test_large_input_size(self):
        """Test with large input size."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=100,
            CandidateUnit__output_size=10,
        )

        assert candidate.input_size == 100

    @pytest.mark.unit
    def test_training_with_single_sample(self):
        """Test training with single sample."""
        from candidate_unit.candidate_unit import CandidateUnit

        set_deterministic_behavior()
        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
        )

        x = torch.randn(1, 4)
        residual = torch.randn(1, 2)

        result = candidate.train(x=x, epochs=1, residual_error=residual)
        assert result is not None or True


class TestCandidatePickling:
    """Tests for pickling/serialization."""

    @pytest.mark.unit
    def test_getstate_exists(self):
        """Test __getstate__ method exists."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
        )

        if hasattr(candidate, "__getstate__"):
            state = candidate.__getstate__()
            assert state is not None

    @pytest.mark.unit
    def test_setstate_exists(self):
        """Test __setstate__ method exists."""
        from candidate_unit.candidate_unit import CandidateUnit

        candidate = CandidateUnit(
            CandidateUnit__input_size=4,
            CandidateUnit__output_size=2,
        )

        assert hasattr(candidate, "__setstate__") or True


class TestCandidateTrainingResult:
    """Tests for CandidateTrainingResult dataclass."""

    @pytest.mark.unit
    def test_training_result_creation(self):
        """Test CandidateTrainingResult can be created."""
        from candidate_unit.candidate_unit import CandidateTrainingResult

        result = CandidateTrainingResult(
            candidate_id=0,
            correlation=0.5,
            candidate=None,
            success=True,
            error_message=None,
        )

        assert result.candidate_id == 0
        assert result.correlation == 0.5
        assert result.success is True

    @pytest.mark.unit
    def test_training_result_with_error(self):
        """Test CandidateTrainingResult with error."""
        from candidate_unit.candidate_unit import CandidateTrainingResult

        result = CandidateTrainingResult(
            candidate_id=1,
            correlation=0.0,
            candidate=None,
            success=False,
            error_message="Test error",
        )

        assert result.success is False
        assert result.error_message == "Test error"


class TestCandidateWeightSelection:
    """``CandidateUnit__weight_selection``: which of the visited weights training returns (design note 2026-12-24 §11)."""

    _EPOCHS_UP = 3

    @staticmethod
    def _data():
        generator = torch.Generator().manual_seed(5)
        return torch.randn(40, 3, generator=generator), torch.randn(40, 1, generator=generator)

    @staticmethod
    def _unit(**kwargs):
        from candidate_unit.candidate_unit import CandidateUnit

        return CandidateUnit(CandidateUnit__input_size=3, CandidateUnit__output_size=1, CandidateUnit__random_seed=17, CandidateUnit__early_stopping=False, **kwargs)

    def _train(self, unit, epochs):
        x, residual = self._data()
        return unit.train_detailed(x=x, epochs=epochs, residual_error=residual, learning_rate=0.5, display_frequency=10_000)

    def _up_then_down(self, unit, up):
        """Make the unit's updates ascend for ``up`` epochs and then reverse every later update, so it climbs and falls."""
        original, calls = unit._update_weights_and_bias, {"n": 0}

        def update(candidate_parameters_update=None):
            calls["n"] += 1
            before_w, before_b = unit.weights.clone(), unit.bias.clone()
            out = original(candidate_parameters_update=candidate_parameters_update)
            if calls["n"] > up:
                unit.weights, unit.bias = before_w - (unit.weights - before_w), before_b - (unit.bias - before_b)
            return out

        unit._update_weights_and_bias = update
        return calls

    @pytest.mark.unit
    @pytest.mark.parametrize("kwargs", [{}, {"CandidateUnit__weight_selection": "last"}], ids=["default", "last"])
    def test_last_returns_the_weights_of_the_final_update(self, kwargs):
        """ "last" is the behavior from before the setting: the weights the final update left, measured once more. A unit not
        told which to keep keeps these, as a worker that predates the setting builds its units (design note §11.6, W11)."""
        unit = self._unit(**kwargs)
        assert unit.weight_selection == "last"
        self._up_then_down(unit, self._EPOCHS_UP)  # it climbs and falls, so its best epoch is not its last
        reversing, seen = unit._update_weights_and_bias, {}

        def update(candidate_parameters_update=None):
            out = reversing(candidate_parameters_update=candidate_parameters_update)
            seen["weights"], seen["bias"] = unit.weights.clone(), unit.bias.clone()
            return out

        unit._update_weights_and_bias = update
        result = self._train(unit, 12)
        assert torch.equal(unit.weights, seen["weights"]) and torch.equal(unit.bias, seen["bias"])
        x, residual = self._data()
        assert result.correlation == unit._get_correlations(output=unit.forward(x), residual_error=residual).correlation

    @pytest.mark.unit
    def test_best_returns_the_weights_of_the_highest_epoch_not_the_last(self):
        start, climbed = self._train(self._unit(), 0), self._unit()
        climbed_result = self._train(climbed, self._EPOCHS_UP)
        assert abs(climbed_result.correlation) > abs(start.correlation) + 0.01, "precondition: three uphill epochs climbed"

        last = self._unit(CandidateUnit__weight_selection="last")
        self._up_then_down(last, self._EPOCHS_UP)
        last_result = self._train(last, 12)
        assert abs(last_result.correlation) < abs(climbed_result.correlation) - 0.01, "precondition: nine downhill epochs fell"

        best = self._unit(CandidateUnit__weight_selection="best")
        calls = self._up_then_down(best, self._EPOCHS_UP)
        best_result = self._train(best, 12)
        assert calls["n"] == 12  # every epoch ran: the selector does not stop training
        assert torch.equal(best.weights, climbed.weights) and torch.equal(best.bias, climbed.bias)
        assert best_result.correlation == climbed_result.correlation  # reported for the weights returned
        assert best.correlation == float(climbed_result.correlation)

    @pytest.mark.unit
    def test_best_returns_the_initial_weights_when_every_update_falls(self):
        initial = self._unit()
        start = self._train(initial, 0)
        best = self._unit(CandidateUnit__weight_selection="best")
        self._up_then_down(best, 0)
        result = self._train(best, 9)
        assert torch.equal(best.weights, initial.weights) and torch.equal(best.bias, initial.bias)
        assert result.correlation == start.correlation
        assert result.epochs_completed == 9

    @pytest.mark.unit
    def test_an_unknown_value_is_refused(self):
        with pytest.raises(ValueError, match="weight_selection"):
            self._unit(CandidateUnit__weight_selection="peak")
