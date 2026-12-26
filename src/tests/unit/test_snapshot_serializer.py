#!/usr/bin/env python
"""
Unit tests for snapshot_serializer.py to improve test coverage.

Tests focus on:
- save_object() method
- Error handling paths
- Edge cases in serialization
- Training data serialization
"""

import os
import sys
import tempfile

import numpy as np
import pytest
import torch

# Add parent directories for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from cascade_correlation.cascade_correlation import CascadeCorrelationNetwork
from cascade_correlation.cascade_correlation_config.cascade_correlation_config import CascadeCorrelationConfig
from snapshots.snapshot_serializer import CascadeHDF5Serializer

# Mark all tests in this file as unit tests
pytestmark = pytest.mark.unit


@pytest.fixture
def temp_file():
    """Create a temporary file for testing."""
    with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
        filepath = f.name
    yield filepath
    if os.path.exists(filepath):
        os.unlink(filepath)


@pytest.fixture
def serializer():
    """Create a serializer instance."""
    return CascadeHDF5Serializer()


@pytest.fixture
def simple_network():
    """Create a simple network for testing."""
    config = CascadeCorrelationConfig.create_simple_config(
        input_size=2,
        output_size=1,
        learning_rate=0.1,
        max_hidden_units=3,
        random_seed=42,
    )
    return CascadeCorrelationNetwork(config=config)


class TestSerializerInit:
    """Tests for serializer initialization."""

    def test_serializer_creates_with_defaults(self):
        """Test that serializer initializes with default values."""
        serializer = CascadeHDF5Serializer()
        assert serializer.version == "2.0.0"
        assert serializer.format_version == "2"
        assert serializer.format_name == "juniper.cascor"

    def test_serializer_has_logger(self):
        """Test that serializer has a logger."""
        serializer = CascadeHDF5Serializer()
        assert serializer.logger is not None


class TestSaveObject:
    """Tests for save_object() method."""

    def test_save_object_creates_file(self, serializer, simple_network, temp_file):
        """Test that save_object creates an HDF5 file."""
        result = serializer.save_object(simple_network, temp_file)
        assert result is True
        assert os.path.exists(temp_file)

    def test_save_object_with_compression(self, serializer, simple_network, temp_file):
        """Test save_object with different compression settings."""
        result = serializer.save_object(simple_network, temp_file, compression="gzip", compression_opts=9)
        assert result is True
        assert os.path.exists(temp_file)

    def test_save_object_creates_parent_directories(self, serializer, simple_network):
        """Test that save_object creates parent directories if needed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            nested_path = os.path.join(tmpdir, "nested", "dir", "file.h5")
            result = serializer.save_object(simple_network, nested_path)
            assert result is True
            assert os.path.exists(nested_path)


class TestSaveNetwork:
    """Tests for save_network() method."""

    def test_save_network_basic(self, serializer, simple_network, temp_file):
        """Test basic network saving."""
        result = serializer.save_network(simple_network, temp_file)
        assert result is True
        assert os.path.exists(temp_file)

    def test_save_network_with_training_state(self, serializer, simple_network, temp_file):
        """Test saving network with training state."""
        result = serializer.save_network(simple_network, temp_file, include_training_state=True)
        assert result is True

    def test_save_network_with_training_data(self, serializer, simple_network, temp_file):
        """Test saving network with training data."""
        # Set up some training data on the network
        simple_network._training_data_x = torch.randn(10, 2)
        simple_network._training_data_y = torch.randn(10, 1)

        result = serializer.save_network(
            simple_network,
            temp_file,
            include_training_state=True,
            include_training_data=True,
        )
        assert result is True


class TestLoadNetwork:
    """Tests for load_network() method."""

    def test_load_network_roundtrip(self, serializer, simple_network, temp_file):
        """Test saving and loading a network."""
        # Save
        serializer.save_network(simple_network, temp_file)

        # Load
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert loaded is not None
        assert loaded.input_size == simple_network.input_size
        assert loaded.output_size == simple_network.output_size

    def test_load_network_preserves_uuid(self, serializer, simple_network, temp_file):
        """Test that loading preserves UUID."""
        original_uuid = simple_network.get_uuid()
        serializer.save_network(simple_network, temp_file)

        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert str(loaded.get_uuid()) == str(original_uuid)

    def test_load_network_preserves_weights(self, serializer, simple_network, temp_file):
        """Test that loading preserves output weights."""
        original_weights = simple_network.output_weights.clone()
        serializer.save_network(simple_network, temp_file)

        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert torch.allclose(loaded.output_weights, original_weights)


class TestVerifyFile:
    """Tests for verify_saved_network() method."""

    def test_verify_valid_file(self, serializer, simple_network, temp_file):
        """Test verification of a valid file."""
        serializer.save_network(simple_network, temp_file)
        result = serializer.verify_saved_network(temp_file)
        assert result.get("valid") is True

    def test_verify_nonexistent_file(self, serializer):
        """Test verification of a non-existent file."""
        result = serializer.verify_saved_network("/nonexistent/path/file.h5")
        assert result.get("valid") is False
        assert "error" in result

    def test_verify_returns_format_info(self, serializer, simple_network, temp_file):
        """Test that verification returns format information."""
        serializer.save_network(simple_network, temp_file)
        result = serializer.verify_saved_network(temp_file)
        assert "format" in result
        assert "format_version" in result


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_save_to_invalid_path(self, serializer, simple_network):
        """Saving to an invalid path raises SnapshotSaveError (C1 / I-3).

        Pre-C1 the failure was swallowed into ``False`` and a failed save was
        indistinguishable from a missing network at the API route."""
        from snapshots.snapshot_errors import SnapshotSaveError

        with pytest.raises(SnapshotSaveError) as excinfo:
            serializer.save_network(simple_network, "/nonexistent/readonly/path.h5")
        assert excinfo.value.__cause__ is not None

    def test_load_from_invalid_path(self, serializer):
        """Test loading from invalid path returns None."""
        result = serializer.load_network("/nonexistent/file.h5", CascadeCorrelationNetwork)
        assert result is None

    def test_save_network_with_hidden_units(self, serializer, temp_file):
        """Test saving network with hidden units."""
        config = CascadeCorrelationConfig.create_simple_config(
            input_size=3,
            output_size=2,
            learning_rate=0.1,
            max_hidden_units=5,
            random_seed=123,
        )
        network = CascadeCorrelationNetwork(config=config)

        # Install through the real growth helpers. Appending to ``hidden_units``
        # directly left ``output_weights`` un-widened -- a network that could not
        # exist, and which D-E's load-time integrity gate now refuses.
        prev_in = network.output_weights.shape[0]
        network._install_hidden_unit(
            weights=torch.randn(prev_in, dtype=torch.float32),
            bias=torch.tensor([0.1], dtype=torch.float32),
            activation_fn=torch.tanh,
            correlation=0.5,
        )
        network._resize_output_layer_for_new_units(num_added=1, prev_input_size=prev_in)

        result = serializer.save_network(network, temp_file)
        assert result is True

        # Verify it can be loaded back
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert len(loaded.hidden_units) == 1


class TestRandomStatePreservation:
    """Tests for random state preservation during serialization."""

    def test_random_seed_preserved(self, serializer, simple_network, temp_file):
        """Test that random seed is preserved."""
        serializer.save_network(simple_network, temp_file, include_training_state=True)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert loaded.random_seed == simple_network.random_seed

    def test_random_seed_restored_as_python_int_not_numpy_scalar(self, serializer, simple_network, temp_file):
        """The restored seed must be a plain ``int`` -- equality alone hides the type.

        h5py returns attribute values as NumPy scalars, and ``np.int64(42) == 42`` is
        True, so ``test_random_seed_preserved`` above passed for the whole life of the
        defect. What broke was the FIRST USE of the value: ``random.Random(np.int64(42))``
        raises ``TypeError`` on Python >= 3.12, and ``_generate_candidate_tasks`` seeds
        its RNG from ``network.random_seed`` -- so every ``/resume`` and ``/retrain``
        died at the first candidate phase (2026-09-08, canopy E2E fixture).
        """
        import random

        serializer.save_network(simple_network, temp_file, include_training_state=True)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)

        assert type(loaded.random_seed) is int, f"random_seed restored as {type(loaded.random_seed).__name__}, not int"
        assert not isinstance(loaded.random_max_value, np.generic)
        assert not isinstance(loaded.sequence_max_value, np.generic)
        assert not isinstance(loaded.random_value_scale, np.generic)
        # The use that failed in production, exercised directly.
        random.Random(loaded.random_seed)

    def test_seed_stored_as_numpy_scalar_in_file_is_coerced_on_load(self, serializer, simple_network, temp_file):
        """A pre-fix snapshot on disk carries ``random/seed`` as ``np.int64``; loading it must coerce."""
        import random

        import h5py

        serializer.save_network(simple_network, temp_file, include_training_state=True)
        with h5py.File(temp_file, "r+") as f:
            # Force the on-disk shape every existing snapshot has (h5py writes ints as np.int64
            # anyway; this makes the precondition explicit rather than incidental).
            f["random"].attrs["seed"] = np.int64(simple_network.random_seed)
        with h5py.File(temp_file, "r") as f:
            assert isinstance(f["random"].attrs["seed"], np.generic), "precondition: the file holds a NumPy scalar"

        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert type(loaded.random_seed) is int
        random.Random(loaded.random_seed)

    def test_deterministic_after_load(self, serializer, simple_network, temp_file):
        """Test that network is deterministic after load with same inputs."""
        x = torch.randn(5, 2)

        # Get output before save
        output_before = simple_network.forward(x)

        # Save and load
        serializer.save_network(simple_network, temp_file, include_training_state=True)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)

        # Get output after load
        output_after = loaded.forward(x)

        assert torch.allclose(output_before, output_after)


class TestRestoredScalarsArePythonTypes:
    """Every scalar a load hands back must be a plain Python type, not a NumPy scalar.

    h5py returns attribute values as NumPy scalars. Three places in cascor cannot take
    them, and all three were hit live on 2026-09-08 by a network restored through
    ``/resume``:

    * ``random.Random(np.int64(42))`` -> TypeError (Python >= 3.12) in candidate seeding;
    * ``(a, b)[np.int64(8) < 1]`` -> ``TypeError: tuple indices must be integers or
      slices, not numpy.bool`` in ``_execute_parallel_training``;
    * ``json.dumps({"learning_rate": np.float64(0.01)})`` -> TypeError inside
      Starlette's ``send_json`` for the ``state`` broadcast -- after which the WebSocket
      manager silently dropped every subscriber.

    Equality never catches any of these (``np.int64(42) == 42``), so these tests assert
    the TYPE and exercise the three uses directly.
    """

    TUNABLES = (
        "learning_rate",
        "candidate_learning_rate",
        "max_hidden_units",
        "correlation_threshold",
        "candidate_pool_size",
        "patience",
        "epochs_max",
        "max_iterations",
        "output_epochs",
        "candidate_patience",
        "candidate_epochs",
        "convergence_threshold",
        "candidate_convergence_threshold",
    )

    def test_runtime_tunables_restore_as_python_scalars(self, serializer, simple_network, temp_file):
        serializer.save_network(simple_network, temp_file, include_training_state=True)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        for key in self.TUNABLES:
            value = getattr(loaded, key, None)
            if value is None:
                continue  # not every tunable is set on a minimal network
            assert not isinstance(value, np.generic), f"{key} restored as {type(value).__name__}"

    def test_restored_tunables_survive_the_three_live_uses(self, serializer, simple_network, temp_file):
        import json
        import random

        serializer.save_network(simple_network, temp_file, include_training_state=True)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        # 1. candidate seeding
        random.Random(loaded.random_seed)
        # 2. the tuple-index idiom in _execute_parallel_training
        pool = loaded.candidate_pool_size
        assert ("fallback", "parallel")[pool < 1] in ("fallback", "parallel")
        # 3. the state broadcast: stdlib json, no default= hook, exactly like send_json
        json.dumps({key: getattr(loaded, key) for key in self.TUNABLES if hasattr(loaded, key)})

    def test_multiprocessing_timeouts_restore_as_python_floats(self, serializer, simple_network, temp_file):
        serializer.save_network(simple_network, temp_file, include_training_state=True)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        for key in ("candidate_training_tasks_queue_timeout", "candidate_training_shutdown_timeout"):
            value = getattr(loaded, key, None)
            if value is not None:
                assert not isinstance(value, np.generic), f"{key} restored as {type(value).__name__}"


class TestConfigSerialization:
    """Tests for configuration serialization."""

    def test_config_roundtrip(self, serializer, temp_file):
        """Test that configuration survives roundtrip."""
        config = CascadeCorrelationConfig.create_simple_config(
            input_size=5,
            output_size=3,
            learning_rate=0.05,
            max_hidden_units=10,
            random_seed=999,
            activation_function_name="sigmoid",
        )
        network = CascadeCorrelationNetwork(config=config)

        serializer.save_network(network, temp_file)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)

        assert loaded.input_size == 5
        assert loaded.output_size == 3
        assert loaded.learning_rate == 0.05
        assert loaded.max_hidden_units == 10


class TestPhase6EA5SnapshotRoundTrip:
    """Phase 6E Sprint A-5 (CAN-014): runtime-tunable training params
    must survive snapshot save → load.

    Pre-A-5, the serializer persisted ``learning_rate`` /
    ``candidate_learning_rate`` / ``max_hidden_units`` / etc., but the
    fields wired through the API surface in PRs #157 / #158 / #162
    (``output_epochs``, ``optimizer_type``, ``activation_function_name``)
    plus a handful of older tunables (``epochs_max``, ``max_iterations``,
    ``candidate_patience``, ``candidate_epochs``,
    ``convergence_threshold``, ``candidate_convergence_threshold``,
    ``init_output_weights``) were silently dropped on load — the
    rehydrated network reverted to construction-time defaults from
    ``CascadeCorrelationConfig``.

    These tests pin the contract: every field listed in
    ``update_params``' whitelist round-trips cleanly through
    ``save_network`` → ``load_network``.
    """

    def test_epochs_max_roundtrip(self, serializer, temp_file):
        config = CascadeCorrelationConfig.create_simple_config(input_size=2, output_size=1, max_hidden_units=3, epochs_max=777)
        network = CascadeCorrelationNetwork(config=config)
        serializer.save_network(network, temp_file)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert loaded.epochs_max == 777

    def test_max_iterations_roundtrip(self, serializer, temp_file):
        config = CascadeCorrelationConfig.create_simple_config(input_size=2, output_size=1, max_hidden_units=3, max_iterations=42)
        network = CascadeCorrelationNetwork(config=config)
        serializer.save_network(network, temp_file)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert loaded.max_iterations == 42

    def test_output_epochs_roundtrip(self, serializer, temp_file):
        config = CascadeCorrelationConfig.create_simple_config(input_size=2, output_size=1, max_hidden_units=3, output_epochs=99)
        network = CascadeCorrelationNetwork(config=config)
        serializer.save_network(network, temp_file)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert loaded.output_epochs == 99

    def test_candidate_patience_roundtrip(self, serializer, temp_file):
        config = CascadeCorrelationConfig.create_simple_config(input_size=2, output_size=1, max_hidden_units=3, candidate_patience=17)
        network = CascadeCorrelationNetwork(config=config)
        serializer.save_network(network, temp_file)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert loaded.candidate_patience == 17

    def test_candidate_epochs_roundtrip(self, serializer, temp_file):
        config = CascadeCorrelationConfig.create_simple_config(input_size=2, output_size=1, max_hidden_units=3, candidate_epochs=33)
        network = CascadeCorrelationNetwork(config=config)
        serializer.save_network(network, temp_file)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert loaded.candidate_epochs == 33

    def test_convergence_threshold_roundtrip(self, serializer, temp_file):
        config = CascadeCorrelationConfig.create_simple_config(input_size=2, output_size=1, max_hidden_units=3, convergence_threshold=0.0042)
        network = CascadeCorrelationNetwork(config=config)
        serializer.save_network(network, temp_file)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert loaded.convergence_threshold == pytest.approx(0.0042)

    def test_candidate_convergence_threshold_roundtrip(self, serializer, temp_file):
        config = CascadeCorrelationConfig.create_simple_config(input_size=2, output_size=1, max_hidden_units=3, candidate_convergence_threshold=0.0033)
        network = CascadeCorrelationNetwork(config=config)
        serializer.save_network(network, temp_file)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert loaded.candidate_convergence_threshold == pytest.approx(0.0033)

    def test_init_output_weights_roundtrip(self, serializer, temp_file):
        config = CascadeCorrelationConfig.create_simple_config(input_size=2, output_size=1, max_hidden_units=3, init_output_weights="random")
        network = CascadeCorrelationNetwork(config=config)
        serializer.save_network(network, temp_file)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert loaded.init_output_weights == "random"

    def test_candidate_weight_selection_roundtrip(self, serializer, temp_file):
        config = CascadeCorrelationConfig.create_simple_config(input_size=2, output_size=1, max_hidden_units=3, candidate_weight_selection="last")
        network = CascadeCorrelationNetwork(config=config)
        serializer.save_network(network, temp_file)
        assert serializer.load_network(temp_file, CascadeCorrelationNetwork).candidate_weight_selection == "last"

    def test_a_snapshot_without_candidate_weight_selection_restores_last(self, serializer, temp_file):
        """Written before the setting existed, a snapshot was trained with "last", the only behavior there was, so it
        resumes with "last" rather than today's default "best"."""
        import h5py

        config = CascadeCorrelationConfig.create_simple_config(input_size=2, output_size=1, max_hidden_units=3, candidate_weight_selection="best")
        serializer.save_network(CascadeCorrelationNetwork(config=config), temp_file)
        with h5py.File(temp_file, "r+") as f:
            del f["config"].attrs["candidate_weight_selection"]
        assert serializer.load_network(temp_file, CascadeCorrelationNetwork).candidate_weight_selection == "last"

    def test_full_tunable_set_roundtrip(self, serializer, temp_file):
        """Every newly-persisted field at once — guards against any single
        field shadowing another (e.g. a name collision between an arch
        attr and a config attr) during load."""
        config = CascadeCorrelationConfig.create_simple_config(
            input_size=2,
            output_size=1,
            max_hidden_units=5,
            epochs_max=1234,
            max_iterations=78,
            output_epochs=66,
            candidate_patience=21,
            candidate_epochs=55,
            convergence_threshold=0.0011,
            candidate_convergence_threshold=0.0012,
            init_output_weights="random",
        )
        network = CascadeCorrelationNetwork(config=config)
        serializer.save_network(network, temp_file)
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert loaded.epochs_max == 1234
        assert loaded.max_iterations == 78
        assert loaded.output_epochs == 66
        assert loaded.candidate_patience == 21
        assert loaded.candidate_epochs == 55
        assert loaded.convergence_threshold == pytest.approx(0.0011)
        assert loaded.candidate_convergence_threshold == pytest.approx(0.0012)
        assert loaded.init_output_weights == "random"

    def test_load_tolerates_legacy_snapshot_missing_new_fields(self, serializer, simple_network, temp_file):
        """A snapshot that pre-dates the A-5 expansion (no new attrs in
        the config group) must still load — the missing fields fall
        back to whatever the freshly-constructed network already has,
        rather than crashing on a missing-key access. Simulate by
        deleting the new attrs after save."""
        import h5py

        serializer.save_network(simple_network, temp_file)
        # Strip the A-5-added attrs to simulate an older snapshot.
        with h5py.File(temp_file, "r+") as f:
            for key in (
                "epochs_max",
                "max_iterations",
                "output_epochs",
                "candidate_patience",
                "candidate_epochs",
                "convergence_threshold",
                "candidate_convergence_threshold",
                "init_output_weights",
            ):
                if key in f["config"].attrs:
                    del f["config"].attrs[key]
        # Load should still succeed — missing fields just don't get
        # re-applied (the constructor's defaults stand).
        loaded = serializer.load_network(temp_file, CascadeCorrelationNetwork)
        assert loaded is not None
        # Non-A-5 fields still round-trip (the rest of the config block
        # was untouched).
        assert loaded.learning_rate == simple_network.learning_rate


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
