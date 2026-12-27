#!/usr/bin/env python
"""Candidate early-stopping hyperparameter plumbing (CASCOR-505).

``candidate_patience`` and ``candidate_convergence_threshold`` are accepted at
the API boundary, whitelisted in ``_apply_params_unlocked``, and set as network
attributes — but the candidate pool constructs its own ``CandidateUnit`` in a
worker process that cannot see ``self``. Before this fix the two values were
never placed in the task payload, so every candidate silently ran the
``CandidateUnit`` module defaults while ``GET /v1/training/params`` echoed the
configured value back.

These tests pin the whole chain, hermetically and without worker processes:

    network attrs
      -> _generate_candidate_tasks   (shm-metadata dict AND legacy tuple)
      -> _build_candidate_inputs     (both payload shapes, plus back-compat)
      -> CandidateUnit(...)          (the constructed unit's own attributes)

The last hop is the one that matters most: this is the CASCOR-P0-005
key-name-mismatch class, where a payload key exists but the constructor reads a
different name and silently receives ``None``/the default. Asserting on the
*constructed unit* rather than on the payload dict is what makes that
undetectable-by-inspection failure visible.

Back-compat is pinned deliberately: a 6-element ``training_inputs`` tuple (the
shape every pre-fix caller and several existing fixtures build) must still
unpack and must still yield the module defaults.

``candidate_weight_selection`` (design note 2026-12-24 §11) travels the same chain
as a ninth, appended element, and is pinned here the same way, together with the
sequential fallback (which once rebuilt a 6-element tuple and dropped all three)
and the gate that keeps a pool off remote workers that do not all honor its value (§11.6, W9).
"""

from unittest.mock import MagicMock, patch

import pytest
import torch

import cascade_correlation.cascade_correlation as cc_mod
from cascade_correlation.cascade_correlation import CascadeCorrelationNetwork
from cascade_correlation.cascade_correlation_config.cascade_correlation_config import CascadeCorrelationConfig
from cascor_constants.constants import _CANDIDATE_UNIT_CONVERGENCE_THRESHOLD, _CANDIDATE_UNIT_PATIENCE, _CANDIDATE_UNIT_WEIGHT_SELECTION

pytestmark = pytest.mark.unit


# Deliberately unlike any default in the tree, so a passing assertion cannot be
# a default coincidentally matching the configured value.
_PATIENCE = 7
_CONVERGENCE = 0.25
_SELECTION = "best"  # not the CandidateUnit's own default, "last" (design note §11.6, W11)
assert _SELECTION != _CANDIDATE_UNIT_WEIGHT_SELECTION


def _candidate_data(input_size=2):
    """The candidate-metadata tuple shape unpacked by ``_build_candidate_inputs``."""
    return (
        0,  # candidate_index (element [0], skipped by the [1:] unpack)
        input_size,
        "Tanh",
        0.1,  # random_value_scale
        "test-uuid",
        42,  # candidate_seed
        1.0,  # random_max_value
        100,  # sequence_max_value
    )


def _tensors(rows=10, cols=2):
    return torch.randn(rows, cols), torch.randn(rows, cols), torch.randn(rows, cols)


def _legacy_tuple(x, y, residual, *, with_controls, with_selection=False, selection=_SELECTION, controls=(_PATIENCE, _CONVERGENCE)):
    """Build a training_inputs tuple in the 9-, 8- or pre-fix 6-element shape."""
    base = (x, 3, y, residual, 0.01, 10)
    if not with_controls:
        return base
    return base + tuple(controls) + ((selection,) if with_selection else ())


# A pool whose early-stopping controls are the unit's defaults, which a worker that predates the controls applies anyway
# (design note §11.7), so the weight-selection gate is tested on its own.
_UNIT_DEFAULT_CONTROLS = (_CANDIDATE_UNIT_PATIENCE, _CANDIDATE_UNIT_CONVERGENCE_THRESHOLD)


class TestGenerateCandidateTasksCarriesControls:
    """``_generate_candidate_tasks`` must put both controls in the task payload."""

    def _network(self):
        config = CascadeCorrelationConfig.create_simple_config(
            input_size=3,
            output_size=2,
            max_hidden_units=3,
            candidate_patience=_PATIENCE,
            candidate_convergence_threshold=_CONVERGENCE,
            candidate_weight_selection=_SELECTION,
        )
        return CascadeCorrelationNetwork(config=config)

    def test_shm_metadata_payload_carries_both_controls(self):
        """OPT-5 SharedMemory path: both controls ride in the metadata dict."""
        net = self._network()
        block = MagicMock()
        block.get_metadata.return_value = {}
        block.name = "fake-shm"

        with patch.object(cc_mod, "SharedTrainingMemory", return_value=block):
            tasks = net._generate_candidate_tasks(torch.zeros(4, 3), torch.zeros(4, 2), torch.zeros(4, 2))

        training_inputs = tasks[0][2]
        assert isinstance(training_inputs, dict)
        assert training_inputs["candidate_patience"] == _PATIENCE
        assert training_inputs["candidate_convergence_threshold"] == _CONVERGENCE
        assert training_inputs["candidate_weight_selection"] == _SELECTION

    def test_legacy_tuple_fallback_carries_both_controls(self):
        """SharedMemory-creation failure falls back to a tuple that still carries them."""
        net = self._network()
        failing_block = MagicMock()
        failing_block.get_metadata.side_effect = RuntimeError("shm metadata boom")

        with patch.object(cc_mod, "SharedTrainingMemory", return_value=failing_block):
            tasks = net._generate_candidate_tasks(torch.zeros(4, 3), torch.zeros(4, 2), torch.zeros(4, 2))

        training_inputs = tasks[0][2]
        assert isinstance(training_inputs, tuple)
        # Appended, not inserted — the first six positions keep their meaning.
        assert len(training_inputs) == 9
        assert training_inputs[1] == net.candidate_epochs
        assert training_inputs[4] == net.candidate_learning_rate
        assert training_inputs[6] == _PATIENCE
        assert training_inputs[7] == _CONVERGENCE
        assert training_inputs[8] == _SELECTION


class TestBuildCandidateInputsSurfacesControls:
    """``_build_candidate_inputs`` must surface both controls from either shape."""

    def test_legacy_eight_tuple_surfaces_controls(self):
        x, y, residual = _tensors()
        task = (0, _candidate_data(), _legacy_tuple(x, y, residual, with_controls=True))

        result = CascadeCorrelationNetwork._build_candidate_inputs(task_data_input=task, worker_uuid="w", worker_id=1)

        assert result["candidate_patience"] == _PATIENCE
        assert result["candidate_convergence_threshold"] == _CONVERGENCE
        # The pre-existing positional fields are untouched by the extension.
        assert result["candidate_epochs"] == 3
        assert result["candidate_learning_rate"] == 0.01
        assert result["candidate_display_frequency"] == 10
        assert torch.equal(result["candidate_input"], x)

    def test_legacy_nine_tuple_surfaces_weight_selection(self):
        x, y, residual = _tensors()
        task = (0, _candidate_data(), _legacy_tuple(x, y, residual, with_controls=True, with_selection=True))

        result = CascadeCorrelationNetwork._build_candidate_inputs(task_data_input=task, worker_uuid="w", worker_id=1)

        assert result["candidate_weight_selection"] == _SELECTION
        assert result["candidate_patience"] == _PATIENCE
        assert result["candidate_convergence_threshold"] == _CONVERGENCE

    def test_legacy_eight_tuple_keeps_the_default_weight_selection(self):
        x, y, residual = _tensors()
        task = (0, _candidate_data(), _legacy_tuple(x, y, residual, with_controls=True))

        result = CascadeCorrelationNetwork._build_candidate_inputs(task_data_input=task, worker_uuid="w", worker_id=1)

        assert result["candidate_weight_selection"] == _CANDIDATE_UNIT_WEIGHT_SELECTION

    def test_legacy_six_tuple_falls_back_to_module_defaults(self):
        """Back-compat: a pre-fix 6-tuple still unpacks, with the defaults it always had."""
        x, y, residual = _tensors()
        task = (0, _candidate_data(), _legacy_tuple(x, y, residual, with_controls=False))

        result = CascadeCorrelationNetwork._build_candidate_inputs(task_data_input=task, worker_uuid="w", worker_id=1)

        assert result["candidate_patience"] == _CANDIDATE_UNIT_PATIENCE
        assert result["candidate_convergence_threshold"] == _CANDIDATE_UNIT_CONVERGENCE_THRESHOLD
        assert result["candidate_weight_selection"] == _CANDIDATE_UNIT_WEIGHT_SELECTION

    def _dict_payload_result(self, payload):
        x, y, residual = _tensors()
        task = (0, _candidate_data(), payload)
        with patch.object(cc_mod.SharedTrainingMemory, "reconstruct_tensors", return_value=([x, y, residual], None)):
            return CascadeCorrelationNetwork._build_candidate_inputs(task_data_input=task, worker_uuid="w", worker_id=1)

    def test_shm_dict_payload_surfaces_controls(self):
        result = self._dict_payload_result(
            {
                "shm_name": "fake",
                "candidate_epochs": 3,
                "candidate_learning_rate": 0.01,
                "candidate_display_frequency": 10,
                "candidate_patience": _PATIENCE,
                "candidate_convergence_threshold": _CONVERGENCE,
                "candidate_weight_selection": _SELECTION,
            }
        )
        assert result["candidate_patience"] == _PATIENCE
        assert result["candidate_convergence_threshold"] == _CONVERGENCE
        assert result["candidate_weight_selection"] == _SELECTION

    def test_shm_dict_payload_without_controls_falls_back(self):
        """Back-compat: a metadata dict built before this fix keeps the module defaults."""
        result = self._dict_payload_result(
            {
                "shm_name": "fake",
                "candidate_epochs": 3,
                "candidate_learning_rate": 0.01,
                "candidate_display_frequency": 10,
            }
        )
        assert result["candidate_patience"] == _CANDIDATE_UNIT_PATIENCE
        assert result["candidate_convergence_threshold"] == _CANDIDATE_UNIT_CONVERGENCE_THRESHOLD
        assert result["candidate_weight_selection"] == _CANDIDATE_UNIT_WEIGHT_SELECTION


class TestWorkerConstructsUnitWithControls:
    """The CASCOR-P0-005 hop: assert on the *constructed* unit, not the payload."""

    def test_worker_builds_candidate_with_configured_controls(self):
        x, y, residual = _tensors()
        task = (0, _candidate_data(), _legacy_tuple(x, y, residual, with_controls=True))

        result = CascadeCorrelationNetwork.train_candidate_worker(task_data_input=task, parallel=False)

        assert result.candidate is not None, "worker returned no candidate; cannot assert construction"
        assert result.candidate.patience == _PATIENCE
        assert result.candidate.convergence_threshold == _CONVERGENCE

    def test_worker_falls_back_to_defaults_for_legacy_payload(self):
        """Negative control — the pre-fix payload must still yield the old behaviour."""
        x, y, residual = _tensors()
        task = (0, _candidate_data(), _legacy_tuple(x, y, residual, with_controls=False))

        result = CascadeCorrelationNetwork.train_candidate_worker(task_data_input=task, parallel=False)

        assert result.candidate is not None
        assert result.candidate.patience == _CANDIDATE_UNIT_PATIENCE
        assert result.candidate.convergence_threshold == _CANDIDATE_UNIT_CONVERGENCE_THRESHOLD


class TestNetworkToConstructedUnitRoundTrip:
    """End-to-end: a network attribute reaches the constructed candidate unit.

    This is the assertion the defect would have failed. It deliberately goes
    through the real ``_generate_candidate_tasks`` -> ``_build_candidate_inputs``
    -> ``CandidateUnit`` chain rather than hand-building a payload, so a future
    change that drops a key anywhere along it fails here.
    """

    @pytest.mark.parametrize("shm_available", [True, False], ids=["shm-dict", "legacy-tuple"])
    def test_configured_controls_reach_the_candidate_unit(self, shm_available):
        config = CascadeCorrelationConfig.create_simple_config(
            input_size=2,
            output_size=2,
            max_hidden_units=3,
            candidate_patience=_PATIENCE,
            candidate_convergence_threshold=_CONVERGENCE,
            candidate_weight_selection=_SELECTION,
        )
        net = CascadeCorrelationNetwork(config=config)
        assert net.candidate_patience == _PATIENCE, "fixture precondition: config value reached the network"

        x, y, residual = _tensors()

        if shm_available:
            block = MagicMock()
            block.get_metadata.return_value = {"shm_name": "fake"}
            with patch.object(cc_mod, "SharedTrainingMemory", return_value=block):
                tasks = net._generate_candidate_tasks(x, y, residual)
            with patch.object(cc_mod.SharedTrainingMemory, "reconstruct_tensors", return_value=([x, y, residual], None)):
                result = CascadeCorrelationNetwork.train_candidate_worker(task_data_input=tasks[0], parallel=False)
        else:
            failing_block = MagicMock()
            failing_block.get_metadata.side_effect = RuntimeError("shm metadata boom")
            with patch.object(cc_mod, "SharedTrainingMemory", return_value=failing_block):
                tasks = net._generate_candidate_tasks(x, y, residual)
            result = CascadeCorrelationNetwork.train_candidate_worker(task_data_input=tasks[0], parallel=False)

        assert result.candidate is not None
        assert result.candidate.patience == _PATIENCE
        assert result.candidate.convergence_threshold == _CONVERGENCE
        assert result.candidate.weight_selection == _SELECTION


class TestSequentialFallbackAndRemoteGate:
    """The two ``_execute_candidate_training`` paths that bypass the task payload's own unpacking."""

    def _network(self):
        config = CascadeCorrelationConfig.create_simple_config(input_size=2, output_size=2, max_hidden_units=3, candidate_patience=_PATIENCE, candidate_convergence_threshold=_CONVERGENCE, candidate_weight_selection=_SELECTION)
        return CascadeCorrelationNetwork(config=config)

    def _shm_tasks(self, net, x, y, residual):
        block = MagicMock()
        block.get_metadata.return_value = {"shm_name": "fake"}
        with patch.object(cc_mod, "SharedTrainingMemory", return_value=block):
            return net._generate_candidate_tasks(x, y, residual)

    def test_sequential_fallback_carries_the_pools_settings(self):
        """A failed parallel pool retrains sequentially with the settings its tasks were built with, not module defaults."""
        net = self._network()
        x, y, residual = _tensors()
        tasks = self._shm_tasks(net, x, y, residual)
        net.candidate_weight_selection = _CANDIDATE_UNIT_WEIGHT_SELECTION  # a change made during the phase must not reach the fallback
        net._task_distributor = MagicMock(remote_worker_count=0)
        net._task_distributor.distribute_and_collect.side_effect = RuntimeError("pool boom")
        with patch.object(cc_mod.SharedTrainingMemory, "reconstruct_tensors", return_value=([x, y, residual], MagicMock())), patch.object(net, "_execute_sequential_training", return_value=["ok"]) as sequential:
            assert net._execute_candidate_training(tasks, 2, candidate_input=x, y=y, residual_error=residual) == ["ok"]
        legacy = sequential.call_args.args[0][0][2]
        assert legacy[6:] == (_PATIENCE, _CONVERGENCE, _SELECTION)

    @pytest.mark.parametrize("selection, remote_used", [("best", False), ("last", True)])
    def test_only_a_last_pool_is_sent_to_remote_workers(self, selection, remote_used):
        """Workers that advertise no rules predate the setting and keep their candidates' last weights, so any other pool, the default "best" included, trains locally."""
        net = self._network()
        net.candidate_weight_selection = selection
        x, y, residual = _tensors()
        tasks = [(i, _candidate_data(), _legacy_tuple(x, y, residual, with_controls=True, with_selection=True, selection=selection, controls=_UNIT_DEFAULT_CONTROLS)) for i in range(3)]
        net._task_distributor = MagicMock(remote_worker_count=2)
        net._task_distributor.remote_worker_capabilities.return_value = [{}, {}]
        net._task_distributor.distribute_and_collect.return_value = ["remote-path"]
        with patch.object(net, "_execute_parallel_training", return_value=["local"]) as parallel:
            results = net._execute_candidate_training(tasks, 2, candidate_input=x, y=y, residual_error=residual)
        assert net._task_distributor.distribute_and_collect.called is remote_used
        assert results == (["remote-path"] if remote_used else ["local"])
        assert parallel.called is not remote_used

    @pytest.mark.parametrize(
        "selection, advertised, remote_used",
        [
            ("best", [["last", "best"], ["last", "best"]], True),
            ("best", [["last", "best"], None], False),  # a worker that advertises nothing predates the setting: "last" only
            ("best", [["last", "best"], ["last"]], False),  # a new worker whose juniper-cascor-model lacks the setting
            ("best", [["last", "best"], "best"], False),  # a string is not a list of rules, though "best" is in "best"
            ("last", [None, ["last", "best"]], True),
            ("last", [[], ["last", "best"]], False),  # a worker without a CandidateUnit applies no rule
        ],
    )
    def test_a_pool_goes_remote_only_when_every_worker_honors_its_selection(self, selection, advertised, remote_used):
        """The coordinator gives a task to whichever worker asks, so one worker that cannot apply the pool's rule keeps it local."""
        net = self._network()
        net.candidate_weight_selection = "last" if selection == "best" else "best"  # the gate reads the pool's tasks, not the network
        x, y, residual = _tensors()
        tasks = [(i, _candidate_data(), _legacy_tuple(x, y, residual, with_controls=True, with_selection=True, selection=selection, controls=_UNIT_DEFAULT_CONTROLS)) for i in range(3)]
        net._task_distributor = MagicMock(remote_worker_count=2)
        net._task_distributor.remote_worker_capabilities.return_value = [{} if a is None else {"candidate_weight_selection": a} for a in advertised]
        net._task_distributor.distribute_and_collect.return_value = ["remote-path"]
        with patch.object(net, "_execute_parallel_training", return_value=["local"]) as parallel:
            results = net._execute_candidate_training(tasks, 2, candidate_input=x, y=y, residual_error=residual)
        assert net._task_distributor.distribute_and_collect.called is remote_used
        assert results == (["remote-path"] if remote_used else ["local"])
        assert parallel.called is not remote_used

    @pytest.mark.parametrize(
        "controls, advertised, remote_used",
        [
            (_UNIT_DEFAULT_CONTROLS, [None, None], True),  # workers that predate the controls apply the defaults anyway
            ((_PATIENCE, _CONVERGENCE), [None, None], False),  # they would train this pool with the defaults
            ((_PATIENCE, _CONVERGENCE), [["candidate_patience", "candidate_convergence_threshold"]] * 2, True),
            ((_PATIENCE, _CONVERGENCE), [["candidate_patience", "candidate_convergence_threshold"], ["candidate_patience"]], False),
            ((_CANDIDATE_UNIT_PATIENCE, _CONVERGENCE), [["candidate_patience", "candidate_convergence_threshold"], None], False),  # one control off its default is enough
        ],
    )
    def test_a_pool_goes_remote_only_when_every_worker_applies_its_controls(self, controls, advertised, remote_used):
        """A pool whose patience or convergence threshold is not the unit's default stays local unless every worker applies both (design note §11.7)."""
        net = self._network()
        x, y, residual = _tensors()
        tasks = [(i, _candidate_data(), _legacy_tuple(x, y, residual, with_controls=True, with_selection=True, selection="last", controls=controls)) for i in range(3)]
        net._task_distributor = MagicMock(remote_worker_count=2)
        net._task_distributor.remote_worker_capabilities.return_value = [{} if a is None else {"candidate_controls": a} for a in advertised]
        net._task_distributor.distribute_and_collect.return_value = ["remote-path"]
        with patch.object(net, "_execute_parallel_training", return_value=["local"]) as parallel:
            results = net._execute_candidate_training(tasks, 2, candidate_input=x, y=y, residual_error=residual)
        assert net._task_distributor.distribute_and_collect.called is remote_used
        assert results == (["remote-path"] if remote_used else ["local"])
        assert parallel.called is not remote_used
