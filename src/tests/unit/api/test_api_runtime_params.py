"""Tests for PATCH /v1/training/params endpoint."""

import annotated_types
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.lifecycle.manager import TrainingLifecycleManager
from api.models.training import TrainingParams, TrainingParamUpdateRequest
from api.settings import Settings

pytestmark = pytest.mark.unit


@pytest.fixture
def test_client():
    """Create a test client with lifecycle manager (lifespan runs)."""
    settings = Settings(auto_start=False)
    app = create_app(settings)
    with TestClient(app) as c:
        yield c


@pytest.fixture
def test_client_with_network(test_client):
    """Create a test client with a network already created."""
    test_client.post("/v1/network", json={"input_size": 2, "output_size": 2})
    return test_client


# Use the existing test fixtures/client patterns from the repo's conftest.py


class TestUpdateTrainingParams:
    """Tests for the PATCH /v1/training/params endpoint."""

    def test_update_params_returns_404_without_network(self, test_client):
        """PATCH /v1/training/params returns 404 when no network exists."""
        response = test_client.patch("/v1/training/params", json={"learning_rate": 0.01})
        assert response.status_code == 404

    def test_update_learning_rate(self, test_client_with_network):
        """PATCH /v1/training/params updates learning_rate successfully."""
        response = test_client_with_network.patch("/v1/training/params", json={"learning_rate": 0.005})
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["data"]["learning_rate"] == pytest.approx(0.005)

    def test_update_multiple_params(self, test_client_with_network):
        """PATCH /v1/training/params updates multiple parameters."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"learning_rate": 0.003, "correlation_threshold": 0.15},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["data"]["learning_rate"] == pytest.approx(0.003)
        assert data["data"]["correlation_threshold"] == pytest.approx(0.15)

    def test_update_max_iterations_updates_live_network(self, test_client_with_network):
        """PATCH /v1/training/params applies max_iterations to the live network."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"max_iterations": 17},
        )
        assert response.status_code == 200
        lifecycle = test_client_with_network.app.state.lifecycle
        assert lifecycle.network.max_iterations == 17

    def test_update_max_iterations_rejects_non_positive_value(self, test_client_with_network):
        """PATCH /v1/training/params enforces max_iterations >= 1."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"max_iterations": 0},
        )
        assert response.status_code == 422

    def test_invalid_candidate_pool_triple_returns_422(self, test_client_with_network):
        """C2.1: InvalidCandidatePoolError must surface as HTTP 422, not ValueError→404.

        ``InvalidCandidatePoolError`` subclasses ``ValueError``. The route has a
        typed ``except InvalidCandidatePoolError`` *before* bare ``ValueError`` so
        canopy gets a 422 with the violation string (toastable) rather than a
        misleading 404. Manager-level raise is covered elsewhere; this pins the
        HTTP mapping.
        """
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"selected_candidates": 5, "candidate_pool_size": 2},
        )
        assert response.status_code == 422
        body = response.json()
        assert body["status"] == "error"
        assert body["error"]["code"] == "HTTP_422"
        msg = body["error"]["message"]
        assert "selected_candidates" in msg
        assert "candidate_pool_size" in msg

    def test_update_params_empty_body_is_noop(self, test_client_with_network):
        """PATCH with empty body returns current params unchanged."""
        response = test_client_with_network.patch("/v1/training/params", json={})
        assert response.status_code == 200

    def test_update_params_while_replaying_returns_409(self, test_client_with_network):
        """CAN-015c: PATCH /params during REPLAYING must be HTTP 409, not 500/404.

        Manager raises RuntimeError; the route must map it to a conflict so
        Canopy can prompt the operator to stop replay first.
        """
        from unittest.mock import patch

        lifecycle = test_client_with_network.app.state.lifecycle
        with patch.object(lifecycle.state_machine, "is_replaying", return_value=True):
            response = test_client_with_network.patch(
                "/v1/training/params",
                json={"learning_rate": 0.005},
            )
        assert response.status_code == 409
        message = response.json()["error"]["message"].lower()
        assert "replay" in message

    def test_patch_semantics_null_fields_ignored(self, test_client_with_network):
        """PATCH semantics: null/missing fields are not applied."""
        # Get current learning_rate
        before = test_client_with_network.get("/v1/training/params").json()["data"]["learning_rate"]
        # PATCH with only correlation_threshold
        test_client_with_network.patch("/v1/training/params", json={"correlation_threshold": 0.2})
        # learning_rate should be unchanged
        after = test_client_with_network.get("/v1/training/params").json()["data"]["learning_rate"]
        assert before == after

    def test_update_init_output_weights(self, test_client_with_network):
        """PATCH /v1/training/params updates init_output_weights on live network."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"init_output_weights": "random"},
        )
        assert response.status_code == 200
        assert test_client_with_network.app.state.lifecycle.network.init_output_weights == "random"

    def test_update_init_output_weights_rejects_invalid_value(self, test_client_with_network):
        """PATCH /v1/training/params rejects unsupported init_output_weights values."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"init_output_weights": "invalid"},
        )
        assert response.status_code == 422

    def test_update_candidate_weight_selection_applies_and_echoes(self, test_client_with_network):
        """PATCH sets the network attribute the next candidate pool reads, and GET echoes it."""
        assert test_client_with_network.get("/v1/training/params").json()["data"]["candidate_weight_selection"] == "best"  # the default
        response = test_client_with_network.patch("/v1/training/params", json={"candidate_weight_selection": "last"})
        assert response.status_code == 200
        assert test_client_with_network.app.state.lifecycle.network.candidate_weight_selection == "last"
        assert test_client_with_network.get("/v1/training/params").json()["data"]["candidate_weight_selection"] == "last"

    def test_update_candidate_weight_selection_rejects_unknown_value(self, test_client_with_network):
        response = test_client_with_network.patch("/v1/training/params", json={"candidate_weight_selection": "peak"})
        assert response.status_code == 422
        assert test_client_with_network.app.state.lifecycle.network.candidate_weight_selection == "best"

    def test_create_network_takes_candidate_weight_selection(self, test_client):
        assert test_client.post("/v1/network", json={"input_size": 2, "output_size": 2, "candidate_weight_selection": "last"}).status_code in (200, 201)
        assert test_client.app.state.lifecycle.network.candidate_weight_selection == "last"
        assert test_client.post("/v1/network", json={"input_size": 2, "output_size": 2, "candidate_weight_selection": "peak"}).status_code == 422

    def test_candidate_weight_selection_values_match_the_constants(self):
        """The REST models repeat the options as a Literal; they must be the unit's options, with the network's default (the unit's
        own default is "last", for callers that predate the setting: design note §11.6, W11)."""
        import typing

        from api.models.network import NetworkCreateRequest
        from cascor_constants.constants import _CANDIDATE_UNIT_WEIGHT_SELECTION_OPTIONS, _CASCADE_CORRELATION_NETWORK_CANDIDATE_WEIGHT_SELECTION

        for model in (TrainingParams, TrainingParamUpdateRequest, NetworkCreateRequest):
            literal = [a for a in typing.get_args(model.model_fields["candidate_weight_selection"].annotation) if a is not type(None)]
            values = typing.get_args(literal[0]) if literal and typing.get_args(literal[0]) else typing.get_args(model.model_fields["candidate_weight_selection"].annotation)
            assert tuple(values) == _CANDIDATE_UNIT_WEIGHT_SELECTION_OPTIONS, model.__name__
        assert NetworkCreateRequest().candidate_weight_selection == _CASCADE_CORRELATION_NETWORK_CANDIDATE_WEIGHT_SELECTION == "best"

    # CAS-002 (Phase 6E Sprint A-1): output_epochs is a per-output-training-phase
    # epoch budget, distinct from the global ``epochs_max``. The network already
    # exposes ``self.output_epochs``; this PR surfaces it on the param-update
    # surface (TrainingParamUpdateRequest) and the get/set lifecycle path.
    def test_update_output_epochs_updates_live_network(self, test_client_with_network):
        """PATCH /v1/training/params applies output_epochs to the live network."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"output_epochs": 250},
        )
        assert response.status_code == 200
        lifecycle = test_client_with_network.app.state.lifecycle
        assert lifecycle.network.output_epochs == 250

    def test_update_output_epochs_rejects_non_positive(self, test_client_with_network):
        """PATCH /v1/training/params enforces output_epochs >= 1 (matches the
        Pydantic validator on TrainingParamUpdateRequest)."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"output_epochs": 0},
        )
        assert response.status_code == 422

    def test_get_training_params_includes_output_epochs(self, test_client_with_network):
        """GET /v1/training/params returns output_epochs alongside the other fields,
        so a reconnecting client can reconcile UI state without falling back to
        stale defaults."""
        response = test_client_with_network.get("/v1/training/params")
        assert response.status_code == 200
        data = response.json()["data"]
        assert "output_epochs" in data
        # Live network has a non-zero default — verify it's a positive int.
        assert isinstance(data["output_epochs"], int)
        assert data["output_epochs"] >= 1

    # CAN-010 / ENH-006 (Phase 6E Sprint A-2): optimizer_type lives in a
    # nested config (network.config.optimizer_config.optimizer_type) rather
    # than directly on the network — runtime patching goes through a
    # special-cased setter in update_params (_write_optimizer_type).
    def test_update_optimizer_type_updates_nested_config(self, test_client_with_network):
        """PATCH /v1/training/params applies optimizer_type to the nested config."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"optimizer_type": "AdamW"},
        )
        assert response.status_code == 200
        lifecycle = test_client_with_network.app.state.lifecycle
        assert lifecycle.network.config.optimizer_config.optimizer_type == "AdamW"

    def test_update_optimizer_type_rejects_unsupported(self, test_client_with_network):
        """Pydantic Literal rejects optimizer names outside the supported set."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"optimizer_type": "NotARealOptimizer"},
        )
        assert response.status_code == 422

    def test_update_optimizer_type_accepts_full_registry(self, test_client_with_network):
        """Each Literal-allowed optimizer is accepted by the API."""
        for name in ("Adam", "AdamW", "SGD", "RMSprop", "NAdam", "RAdam", "Adamax", "Adagrad"):
            response = test_client_with_network.patch(
                "/v1/training/params",
                json={"optimizer_type": name},
            )
            assert response.status_code == 200, f"PATCH rejected supported optimizer {name!r}"

    def test_get_training_params_includes_optimizer_type(self, test_client_with_network):
        """GET surfaces optimizer_type so UI clients can reconcile after reconnect."""
        response = test_client_with_network.get("/v1/training/params")
        assert response.status_code == 200
        data = response.json()["data"]
        assert "optimizer_type" in data
        assert data["optimizer_type"] in {
            "Adam",
            "AdamW",
            "SGD",
            "RMSprop",
            "NAdam",
            "RAdam",
            "Adamax",
            "Adagrad",
            "Adadelta",
            "Adafactor",
            "ASGD",
            "LBFGS",
            "Rprop",
            "Muon",
        }

    def test_update_optimizer_type_round_trip(self, test_client_with_network):
        """PATCH then GET — the optimizer_type round-trips correctly."""
        test_client_with_network.patch("/v1/training/params", json={"optimizer_type": "SGD"})
        data = test_client_with_network.get("/v1/training/params").json()["data"]
        assert data["optimizer_type"] == "SGD"

    # CAN-011 (Phase 6E Sprint A-3): activation_function_name surface.
    # Lives on the network directly but requires re-running
    # ``_init_activation_function`` to refresh ``activation_fn`` /
    # ``activation_fn_no_diff`` from the registry — the runtime PATCH path
    # goes through ``_write_activation_function_name`` which sets
    # ``config.activation_function_name`` and re-runs the init routine.
    def test_update_activation_function_updates_live_network(self, test_client_with_network):
        """PATCH /v1/training/params applies activation_function_name and re-inits the activation."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"activation_function_name": "ReLU"},
        )
        assert response.status_code == 200
        lifecycle = test_client_with_network.app.state.lifecycle
        assert lifecycle.network.activation_function_name == "ReLU"
        # The re-init also refreshes ``activation_fn`` / ``activation_fn_no_diff``
        # from the registry, so the network is actually using the new function
        # rather than the surface attribute drifting from the live module.
        assert lifecycle.network.activation_fn_no_diff is not None
        assert lifecycle.network.config.activation_function_name == "ReLU"

    def test_update_activation_function_rejects_unsupported(self, test_client_with_network):
        """Pydantic Literal rejects activation names outside the supported registry."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"activation_function_name": "NotARealActivation"},
        )
        assert response.status_code == 422

    def test_update_activation_function_accepts_full_registry(self, test_client_with_network):
        """Each Literal-allowed activation function is accepted by the API."""
        for name in (
            "Identity",
            "Tanh",
            "Sigmoid",
            "ReLU",
            "LeakyReLU",
            "ELU",
            "SELU",
            "GELU",
            "Softmax",
            "Softplus",
            "Hardtanh",
            "Softshrink",
            "Tanhshrink",
            "tanh",
            "sigmoid",
            "relu",
        ):
            response = test_client_with_network.patch(
                "/v1/training/params",
                json={"activation_function_name": name},
            )
            assert response.status_code == 200, f"PATCH rejected supported activation {name!r}"

    def test_get_training_params_includes_activation_function(self, test_client_with_network):
        """GET surfaces activation_function_name so UI clients can reconcile after reconnect."""
        response = test_client_with_network.get("/v1/training/params")
        assert response.status_code == 200
        data = response.json()["data"]
        assert "activation_function_name" in data
        assert data["activation_function_name"] in {
            "Identity",
            "Tanh",
            "Sigmoid",
            "ReLU",
            "LeakyReLU",
            "ELU",
            "SELU",
            "GELU",
            "Softmax",
            "Softplus",
            "Hardtanh",
            "Softshrink",
            "Tanhshrink",
            "tanh",
            "sigmoid",
            "relu",
        }

    def test_update_activation_function_round_trip(self, test_client_with_network):
        """PATCH then GET — the activation_function_name round-trips correctly."""
        test_client_with_network.patch("/v1/training/params", json={"activation_function_name": "GELU"})
        data = test_client_with_network.get("/v1/training/params").json()["data"]
        assert data["activation_function_name"] == "GELU"

    # CAS-006 (Phase 6E Sprint A-4): auto_snap_best is a lifecycle-level
    # toggle (not a network attribute). Runtime PATCH lands on
    # ``self._auto_snap_best`` / ``self._auto_snap_min_epochs`` on the
    # lifecycle manager, and ``get_training_params`` surfaces the
    # current values. The functional behavior — the epoch_end callback
    # actually saving a snapshot when accuracy beats the best — is
    # exercised by ``TestAutoSnapBestCallback`` further down.
    def test_update_auto_snap_best_updates_lifecycle_flag(self, test_client_with_network):
        """PATCH /v1/training/params toggles auto_snap_best on the lifecycle."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"auto_snap_best": True},
        )
        assert response.status_code == 200
        lifecycle = test_client_with_network.app.state.lifecycle
        assert lifecycle._auto_snap_best is True

    def test_update_auto_snap_min_epochs_updates_lifecycle(self, test_client_with_network):
        """PATCH /v1/training/params updates auto_snap_min_epochs on the lifecycle."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"auto_snap_min_epochs": 200},
        )
        assert response.status_code == 200
        lifecycle = test_client_with_network.app.state.lifecycle
        assert lifecycle._auto_snap_min_epochs == 200

    def test_update_auto_snap_min_epochs_rejects_negative(self, test_client_with_network):
        """PATCH /v1/training/params enforces ``auto_snap_min_epochs >= 0``."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"auto_snap_min_epochs": -1},
        )
        assert response.status_code == 422

    def test_get_training_params_includes_auto_snap_fields(self, test_client_with_network):
        """GET surfaces both auto_snap_* fields so a reconnecting client can reconcile."""
        response = test_client_with_network.get("/v1/training/params")
        assert response.status_code == 200
        data = response.json()["data"]
        assert "auto_snap_best" in data
        assert "auto_snap_min_epochs" in data
        assert isinstance(data["auto_snap_best"], bool)
        assert isinstance(data["auto_snap_min_epochs"], int)
        assert data["auto_snap_min_epochs"] >= 0

    def test_update_auto_snap_round_trip(self, test_client_with_network):
        """PATCH then GET — both auto_snap_* fields round-trip correctly."""
        test_client_with_network.patch(
            "/v1/training/params",
            json={"auto_snap_best": True, "auto_snap_min_epochs": 75},
        )
        data = test_client_with_network.get("/v1/training/params").json()["data"]
        assert data["auto_snap_best"] is True
        assert data["auto_snap_min_epochs"] == 75

    def test_update_auto_snap_best_resets_metric_tracker_on_toggle_on(self, test_client_with_network):
        """Toggling auto_snap_best from False -> True resets the best-metric tracker.

        Otherwise a previous run's accuracy ceiling would suppress every
        snapshot in the new run — an obvious footgun if the user enables
        the feature mid-session after some earlier experiment.
        """
        lifecycle = test_client_with_network.app.state.lifecycle
        # Simulate a prior run leaving a stale tracker (without disturbing
        # any lifecycle thread state).
        with lifecycle._auto_snap_lock:
            lifecycle._auto_snap_best_metric = 0.95
        # Toggle on via the API.
        test_client_with_network.patch("/v1/training/params", json={"auto_snap_best": True})
        assert lifecycle._auto_snap_best is True
        assert lifecycle._auto_snap_best_metric is None

    # SEC-F10 (HO-5): the runtime PATCH model must enforce the SAME upper
    # ceilings as the start-of-training TrainingParams model. Before SEC-F10,
    # TrainingParamUpdateRequest carried only lower bounds, so an out-of-range
    # runtime value (e.g. max_hidden_units=999999999) was accepted against a
    # live network. These cases pin both ends of every mirrored bound.
    @pytest.mark.parametrize(
        "field, value",
        [
            ("learning_rate", 10.5),  # le=10.0
            ("candidate_learning_rate", 25.0),  # le=10.0
            ("correlation_threshold", 1.01),  # le=1.0
            ("candidate_pool_size", 257),  # le=256
            ("max_hidden_units", 999_999_999),  # le=10_000 (the HO-5 live-confirmed payload)
            # ("epochs_max", ...) removed in C2b (Q1): the field is deprecated input —
            # floor-only, accepted-and-skip-reported; see TestEpochsMaxDeprecatedInput.
            ("patience", 100_001),  # le=100_000
            ("candidate_patience", 100_001),  # le=100_000
            ("candidate_epochs", 1_000_001),  # le=1_000_000
            ("output_epochs", 1_000_001),  # le=1_000_000
            ("selected_candidates", 257),  # le=256
            ("top_candidates", 257),  # le=256
            ("random_candidates", 257),  # le=256
        ],
    )
    def test_update_params_rejects_over_ceiling(self, test_client_with_network, field, value):
        """PATCH with a value above the mirrored TrainingParams ceiling → 422."""
        response = test_client_with_network.patch("/v1/training/params", json={field: value})
        assert response.status_code == 422, f"{field}={value} should exceed its ceiling: {response.text}"

    @pytest.mark.parametrize(
        "field, value",
        [
            ("learning_rate", -0.1),  # gt=0
            ("candidate_learning_rate", 0),  # gt=0
            ("correlation_threshold", 0),  # gt=0
            ("candidate_pool_size", 0),  # ge=1
            ("max_hidden_units", 0),  # ge=1
            ("epochs_max", 0),  # ge=1
            ("patience", 0),  # ge=1
            ("convergence_threshold", 0),  # gt=0
            ("candidate_convergence_threshold", -0.001),  # gt=0
            ("candidate_patience", -5),  # ge=1
            ("candidate_epochs", 0),  # ge=1
            ("output_epochs", 0),  # ge=1
            ("selected_candidates", 0),  # ge=1
            ("top_candidates", -1),  # ge=0
            ("random_candidates", -1),  # ge=0
        ],
    )
    def test_update_params_rejects_below_floor(self, test_client_with_network, field, value):
        """PATCH with a value below the field floor (negative / non-positive) → 422."""
        response = test_client_with_network.patch("/v1/training/params", json={field: value})
        assert response.status_code == 422, f"{field}={value} should violate its floor: {response.text}"

    @pytest.mark.parametrize(
        "field, value",
        [
            ("learning_rate", 10.0),  # exactly le
            ("candidate_learning_rate", 0.01),
            ("correlation_threshold", 1.0),  # exactly le
            ("candidate_pool_size", 256),  # exactly le
            ("max_hidden_units", 10_000),  # exactly le
            ("epochs_max", 1_000_000),  # C2b: accepted (deprecated input; skip-reported, no ceiling)
            ("patience", 100_000),  # exactly le
            ("convergence_threshold", 0.0001),
            ("candidate_convergence_threshold", 0.0001),
            ("candidate_patience", 50),
            ("candidate_epochs", 500),
            ("output_epochs", 250),
        ],
    )
    def test_update_params_accepts_in_range_boundary(self, test_client_with_network, field, value):
        """PATCH with an in-range value (including the exact ceiling) → 200."""
        response = test_client_with_network.patch("/v1/training/params", json={field: value})
        assert response.status_code == 200, f"{field}={value} should be in range: {response.text}"


@pytest.mark.unit
class TestAppliedSkippedReporting:
    """C2a (I-4 / T3): PATCH /v1/training/params accounts for EVERY requested key.

    The success ``data`` carries the full params echo plus additive
    ``applied: [key, ...]`` and ``skipped: [{"key", "reason"}, ...]`` fields.
    Before C2a, ``_apply_params_unlocked`` silently dropped whitelisted keys
    failing ``hasattr(self.network, k)`` while returning 200 — the latent
    generator behind canopy's applied-yet-error verification divergence
    (training-runtime-defects plan §4 I-4).
    """

    def test_all_valid_keys_reported_applied(self, test_client_with_network):
        """Every valid requested key lands in ``applied``; ``skipped`` is empty; the full params echo is intact."""
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"learning_rate": 0.004, "patience": 12},
        )
        assert response.status_code == 200
        data = response.json()["data"]
        assert set(data["applied"]) == {"learning_rate", "patience"}
        assert data["skipped"] == []
        # The pre-C2a params echo is unchanged (additive contract): the PATCHed
        # values round-trip and untouched surface keys are still present.
        assert data["learning_rate"] == pytest.approx(0.004)
        assert data["patience"] == 12
        assert "epochs_max" in data
        assert "optimizer_type" in data

    def test_whitelisted_but_absent_attribute_reported_skipped(self, test_client_with_network):
        """A whitelisted key the live network object lacks is reported as
        ``skipped(no-such-attribute)`` while the rest of the PATCH applies with
        200 semantics — the exact silent-drop case C2a kills."""
        lifecycle = test_client_with_network.app.state.lifecycle
        delattr(lifecycle.network, "multi_candidate")
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"multi_candidate": True, "learning_rate": 0.006},
        )
        assert response.status_code == 200
        data = response.json()["data"]
        assert data["applied"] == ["learning_rate"]
        assert data["skipped"] == [{"key": "multi_candidate", "reason": "no-such-attribute"}]
        assert lifecycle.network.learning_rate == pytest.approx(0.006)
        # The absent attribute was never materialized by the PATCH.
        assert not hasattr(lifecycle.network, "multi_candidate")

    def test_empty_body_reports_empty_applied_and_skipped(self, test_client_with_network):
        """PATCH {} — nothing requested, nothing applied, nothing skipped."""
        response = test_client_with_network.patch("/v1/training/params", json={})
        assert response.status_code == 200
        data = response.json()["data"]
        assert data["applied"] == []
        assert data["skipped"] == []

    def test_bound_violation_remains_atomic_422(self, test_client_with_network):
        """A single out-of-bound key still rejects the WHOLE body at request-model
        validation (deliberate — C2a adds reporting, not partial apply): the
        in-range sibling key must NOT land. (C2b: the violating key switched from
        ``epochs_max`` — now a floor-only deprecated input — to ``output_epochs``.)"""
        lifecycle = test_client_with_network.app.state.lifecycle
        before = lifecycle.network.learning_rate
        response = test_client_with_network.patch(
            "/v1/training/params",
            json={"learning_rate": 0.008, "output_epochs": 1_000_001},  # output_epochs le=1_000_000
        )
        assert response.status_code == 422
        assert lifecycle.network.learning_rate == pytest.approx(before)


@pytest.mark.unit
class TestAutoSnapBestCallback:
    """Functional tests for the CAS-006 epoch_end callback.

    The route-level tests above cover the wiring (PATCH lands the flag,
    GET surfaces it, validation rejects bad values). These tests cover
    the actual behavior: when ``monitor.on_epoch_end`` fires,
    does the lifecycle save a snapshot at the right moments and skip
    the wrong ones?
    """

    def test_callback_skips_when_disabled(self):
        """Default state: feature off → no snapshot saved no matter what."""
        from unittest.mock import MagicMock

        from api.lifecycle.manager import TrainingLifecycleManager

        mgr = TrainingLifecycleManager()
        mgr.create_network(input_size=2, output_size=2)
        mgr.save_snapshot = MagicMock()  # type: ignore[method-assign]
        # auto_snap_best defaults to False.
        mgr._maybe_auto_snap_callback(metrics={"validation_accuracy": 0.99}, epoch=1000, loss=0.01, accuracy=0.99)
        mgr.save_snapshot.assert_not_called()
        mgr.shutdown()

    def test_callback_skips_during_warmup(self):
        """Even with feature on, snapshots are suppressed until ``auto_snap_min_epochs`` is reached."""
        from unittest.mock import MagicMock

        from api.lifecycle.manager import TrainingLifecycleManager

        mgr = TrainingLifecycleManager()
        mgr.create_network(input_size=2, output_size=2)
        mgr.save_snapshot = MagicMock()  # type: ignore[method-assign]
        with mgr._auto_snap_lock:
            mgr._auto_snap_best = True
            mgr._auto_snap_min_epochs = 100
        mgr._maybe_auto_snap_callback(metrics={"validation_accuracy": 0.5}, epoch=10, loss=0.5, accuracy=0.5)
        mgr._maybe_auto_snap_callback(metrics={"validation_accuracy": 0.9}, epoch=99, loss=0.1, accuracy=0.9)
        mgr.save_snapshot.assert_not_called()
        mgr.shutdown()

    def test_callback_saves_on_first_eligible_epoch(self):
        """First eligible epoch (post-warmup, accuracy > None) saves a snapshot."""
        from unittest.mock import MagicMock

        from api.lifecycle.manager import TrainingLifecycleManager

        mgr = TrainingLifecycleManager()
        mgr.create_network(input_size=2, output_size=2)
        mgr.save_snapshot = MagicMock(return_value={"id": "snap_x"})  # type: ignore[method-assign]
        with mgr._auto_snap_lock:
            mgr._auto_snap_best = True
            mgr._auto_snap_min_epochs = 50
            mgr._auto_snap_best_metric = None
        mgr._maybe_auto_snap_callback(metrics={"validation_accuracy": 0.7}, epoch=50, loss=0.3, accuracy=0.6)
        assert mgr.save_snapshot.call_count == 1
        # Should track the validation_accuracy, not the (lower) training accuracy.
        assert mgr._auto_snap_best_metric == 0.7
        # Description carries the epoch + accuracy so the snapshot list is human-readable.
        kwargs = mgr.save_snapshot.call_args.kwargs
        assert "epoch=50" in kwargs.get("description", "")
        assert "0.700000" in kwargs.get("description", "")
        mgr.shutdown()

    def test_callback_only_snaps_on_strict_improvement(self):
        """Tied or worse accuracy after the first save → no additional snapshots."""
        from unittest.mock import MagicMock

        from api.lifecycle.manager import TrainingLifecycleManager

        mgr = TrainingLifecycleManager()
        mgr.create_network(input_size=2, output_size=2)
        mgr.save_snapshot = MagicMock(return_value={"id": "snap_x"})  # type: ignore[method-assign]
        with mgr._auto_snap_lock:
            mgr._auto_snap_best = True
            mgr._auto_snap_min_epochs = 0
        mgr._maybe_auto_snap_callback(metrics={"validation_accuracy": 0.8}, epoch=10, loss=0.2, accuracy=0.8)
        mgr._maybe_auto_snap_callback(metrics={"validation_accuracy": 0.8}, epoch=11, loss=0.2, accuracy=0.8)  # tie
        mgr._maybe_auto_snap_callback(metrics={"validation_accuracy": 0.79}, epoch=12, loss=0.21, accuracy=0.79)  # worse
        mgr._maybe_auto_snap_callback(metrics={"validation_accuracy": 0.85}, epoch=13, loss=0.15, accuracy=0.85)  # better → snap
        assert mgr.save_snapshot.call_count == 2
        assert mgr._auto_snap_best_metric == 0.85
        mgr.shutdown()

    def test_callback_falls_back_to_training_accuracy_without_validation(self):
        """When ``validation_accuracy`` is None, the callback uses ``accuracy`` instead."""
        from unittest.mock import MagicMock

        from api.lifecycle.manager import TrainingLifecycleManager

        mgr = TrainingLifecycleManager()
        mgr.create_network(input_size=2, output_size=2)
        mgr.save_snapshot = MagicMock(return_value={"id": "snap_x"})  # type: ignore[method-assign]
        with mgr._auto_snap_lock:
            mgr._auto_snap_best = True
            mgr._auto_snap_min_epochs = 0
        mgr._maybe_auto_snap_callback(metrics={"validation_accuracy": None}, epoch=5, loss=0.3, accuracy=0.7)
        assert mgr.save_snapshot.call_count == 1
        assert mgr._auto_snap_best_metric == 0.7
        mgr.shutdown()

    def test_callback_swallows_save_snapshot_exceptions(self):
        """A failing ``save_snapshot`` must not crash the training loop."""
        from unittest.mock import MagicMock

        from api.lifecycle.manager import TrainingLifecycleManager

        mgr = TrainingLifecycleManager()
        mgr.create_network(input_size=2, output_size=2)
        mgr.save_snapshot = MagicMock(side_effect=RuntimeError("disk full"))  # type: ignore[method-assign]
        with mgr._auto_snap_lock:
            mgr._auto_snap_best = True
            mgr._auto_snap_min_epochs = 0
        # Should NOT raise — the exception is caught and logged.
        mgr._maybe_auto_snap_callback(metrics={"validation_accuracy": 0.9}, epoch=5, loss=0.1, accuracy=0.9)
        assert mgr.save_snapshot.call_count == 1
        mgr.shutdown()

    def test_callback_subscribed_to_epoch_end_event(self):
        """The callback is registered on ``monitor.epoch_end`` at __init__."""
        from unittest.mock import MagicMock

        from api.lifecycle.manager import TrainingLifecycleManager

        mgr = TrainingLifecycleManager()
        mgr.create_network(input_size=2, output_size=2)
        # Stub the actual snapshot so we can observe firing.
        mgr.save_snapshot = MagicMock(return_value={"id": "snap_x"})  # type: ignore[method-assign]
        with mgr._auto_snap_lock:
            mgr._auto_snap_best = True
            mgr._auto_snap_min_epochs = 0
        # Trigger the public monitor event — the lifecycle's callback
        # registration must wire through.
        mgr.monitor.on_epoch_end(epoch=10, loss=0.2, accuracy=0.8, learning_rate=0.01, validation_accuracy=0.85)
        assert mgr.save_snapshot.call_count == 1
        mgr.shutdown()


def _numeric_bounds(field_info) -> dict:
    """Extract the ge/gt/le/lt numeric constraints from a Pydantic v2 FieldInfo.

    Pydantic v2 stores ``Field(ge=..., le=...)`` constraints as
    ``annotated_types`` marker objects in ``FieldInfo.metadata``. This
    normalises them into a plain comparable dict so two models' fields can
    be checked for identical bounds.
    """
    bounds: dict = {}
    for meta in field_info.metadata:
        if isinstance(meta, annotated_types.Ge):
            bounds["ge"] = meta.ge
        elif isinstance(meta, annotated_types.Gt):
            bounds["gt"] = meta.gt
        elif isinstance(meta, annotated_types.Le):
            bounds["le"] = meta.le
        elif isinstance(meta, annotated_types.Lt):
            bounds["lt"] = meta.lt
    return bounds


@pytest.mark.unit
class TestParamModelBoundsParity:
    """SEC-F10 (HO-5): the runtime PATCH model must not diverge from the
    start-of-training model on any shared field's numeric bounds.

    ``TrainingParams`` (POST /v1/training/start) always carried upper
    ceilings; ``TrainingParamUpdateRequest`` (PATCH /v1/training/params and
    the WS ``set_params`` command) historically carried only lower bounds,
    letting a runtime update smuggle an out-of-range value past the start
    ceilings. This pins the two models in lock-step so the gap cannot
    silently reopen.
    """

    def test_shared_fields_have_identical_numeric_bounds(self):
        start_fields = TrainingParams.model_fields
        update_fields = TrainingParamUpdateRequest.model_fields
        shared = set(start_fields) & set(update_fields)
        assert shared, "expected overlapping fields between the two models"
        mismatches = {}
        for name in sorted(shared):
            start_bounds = _numeric_bounds(start_fields[name])
            update_bounds = _numeric_bounds(update_fields[name])
            if start_bounds != update_bounds:
                mismatches[name] = {"start": start_bounds, "update": update_bounds}
        assert not mismatches, f"runtime/start numeric-bound divergence (SEC-F10): {mismatches}"

    def test_update_model_defines_restored_ceilings(self):
        """Anchor the specific ceilings SEC-F10 restored (regression guard).

        C2b (Q1): ``epochs_max`` left this list — it is a deprecated, floor-only
        input now (derived read-only; ceiling deliberately dropped so clients
        echoing the derived value back are not 422-rejected). Its absence-of-
        ceiling is pinned by ``TestEpochsMaxDeprecatedInput``."""
        fields = TrainingParamUpdateRequest.model_fields
        assert _numeric_bounds(fields["max_hidden_units"]).get("le") == 10_000
        assert _numeric_bounds(fields["learning_rate"]).get("le") == 10.0
        assert _numeric_bounds(fields["candidate_learning_rate"]).get("le") == 10.0
        assert _numeric_bounds(fields["candidate_pool_size"]).get("le") == 256
        assert _numeric_bounds(fields["patience"]).get("le") == 100_000
        assert _numeric_bounds(fields["candidate_patience"]).get("le") == 100_000
        assert _numeric_bounds(fields["candidate_epochs"]).get("le") == 1_000_000
        assert _numeric_bounds(fields["output_epochs"]).get("le") == 1_000_000
        assert _numeric_bounds(fields["selected_candidates"]).get("le") == 256
        assert _numeric_bounds(fields["top_candidates"]).get("le") == 256
        assert _numeric_bounds(fields["random_candidates"]).get("le") == 256
