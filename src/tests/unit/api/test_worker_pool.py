"""``/ws/v1/workers``, served by juniper-service-core's worker pool through cascor's adapter (worker-pool migration, stages 3 to 5).

Each case drives the real app (``create_app`` with its lifespan) through Starlette's ``TestClient``, as a
juniper-cascor-worker would: register, take a ``task_assign`` and its tensor frames, send a ``task_result``
and its frames. The cascade's side is the coordinator on ``app.state``, called as
``CascadeCorrelationNetwork._dispatch_to_remote_workers`` calls it.

Where cascor's deleted pool behaved differently by ruling, the case says which row of the plan's §3 table and
which ruling (juniper-ml's ``notes/JUNIPER_2026-12-19_JUNIPER-ECOSYSTEM_CASCOR-WORKER-POOL-MIGRATION-PLAN.md``).
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from api.app import create_app
from api.settings import Settings
from api.workers.protocol import BinaryFrame

_ROUND_TENSORS = {
    "candidate_input": np.arange(6, dtype=np.float32).reshape(3, 2),
    "y": np.array([[1.0], [0.0], [1.0]], dtype=np.float32),
    "residual_error": np.array([[0.5], [-0.25], [0.125]], dtype=np.float32),
}
_SPEC = {
    "candidate_index": 7,
    "candidate_data": {"input_size": 2, "activation_name": "tanh", "random_value_scale": 0.1, "candidate_uuid": "u-7", "candidate_seed": 11, "random_max_value": 3, "sequence_max_value": 5},
    "training_params": {"epochs": 4, "learning_rate": 0.01, "display_frequency": 1},
}
_WEIGHTS = np.array([0.25, -0.5], dtype=np.float32)


def _client(**overrides) -> TestClient:
    return TestClient(create_app(Settings(auto_start=False, **overrides)))


def _connect(client: TestClient):
    # tests/conftest.py gives every test WebSocket a browser Origin, which the worker endpoint refuses (4003). A
    # juniper-cascor-worker sends none; an empty one is read as none.
    return client.websocket_connect("/ws/v1/workers", headers={"origin": ""})


def _register(ws) -> str:
    assert ws.receive_json() == {"type": "connection_established", "data": {"channel": "workers"}}
    ws.send_json({"type": "register", "worker_id": "probe-worker", "capabilities": {"cpu_cores": 1}})
    ack = ws.receive_json()
    assert ack["type"] == "registration_ack"
    return ack["worker_id"]


def _receive_assignment(ws) -> tuple[dict, dict[str, np.ndarray]]:
    msg = ws.receive_json()
    assert msg["type"] == "task_assign"
    return msg, {name: BinaryFrame.decode(ws.receive_bytes()) for name in msg["tensor_manifest"]}


def _send_result(ws, task_id, *, weights=_WEIGHTS, manifest=None, frames=None, correlation=0.75, success=True) -> None:
    if manifest is None:
        manifest = {"weights": {"shape": list(weights.shape), "dtype": str(weights.dtype)}}
    ws.send_json({"type": "task_result", "task_id": task_id, "candidate_id": 7, "candidate_uuid": "u-7", "correlation": correlation, "success": success, "epochs_completed": 4, "activation_name": "tanh", "tensor_manifest": manifest, "training_duration": 1.5})
    for frame in [BinaryFrame.encode(weights)] if frames is None else frames:
        ws.send_bytes(frame)


@pytest.mark.unit
class TestWorkerPool:
    """The contract a juniper-cascor-worker and the cascade rely on."""

    def test_a_round_trips_from_cascade_to_worker_and_back(self):
        with _client() as client:
            coordinator = client.app.state.worker_coordinator
            [task_id] = coordinator.submit_tasks("round-1", [_SPEC], _ROUND_TENSORS)
            with _connect(client) as ws:
                _register(ws)
                msg, tensors = _receive_assignment(ws)
                assert (msg["task_id"], msg["round_id"], msg["candidate_index"]) == (task_id, "round-1", 7)
                assert msg["candidate_data"] == _SPEC["candidate_data"] and msg["training_params"] == _SPEC["training_params"]
                assert list(tensors) == list(_ROUND_TENSORS)
                for name, arr in _ROUND_TENSORS.items():
                    np.testing.assert_array_equal(tensors[name], arr)
                _send_result(ws, task_id)
                assert ws.receive_json() == {"type": "result_ack", "task_id": task_id, "status": "accepted"}
                [result] = coordinator.collect_results(timeout=2.0)
            assert (result.task_id, result.round_id, result.candidate_id, result.correlation, result.success) == (task_id, "round-1", 7, 0.75, True)
            np.testing.assert_array_equal(result.tensors["weights"], _WEIGHTS)

    def test_a_rejected_result_is_retried_once_then_waits_for_the_sweep(self):
        # A success without weights is rejected and requeued once per task per round (juniper-cascor#792's cap).
        with _client() as client:
            [task_id] = client.app.state.worker_coordinator.submit_tasks("round-1", [_SPEC], _ROUND_TENSORS)
            with _connect(client) as ws:
                _register(ws)
                _receive_assignment(ws)
                _send_result(ws, task_id, manifest={}, frames=[])
                assert ws.receive_json()["status"] == "rejected"
                again, _ = _receive_assignment(ws)
                assert again["task_id"] == task_id
                _send_result(ws, task_id, manifest={}, frames=[])
                assert ws.receive_json()["status"] == "rejected"
                ws.send_json({"type": "heartbeat"})
                # The worker keeps the task: the heartbeat is answered and nothing is dispatched.
                assert ws.receive_json()["type"] == "heartbeat"
                ws.send_json({"type": "heartbeat"})
                assert ws.receive_json()["type"] == "heartbeat"

    def test_an_undecodable_frame_puts_the_task_back_at_once(self):
        # Row 1: the parse rejects it (cascor's deleted stream aborted the result with an error frame).
        with _client() as client:
            [task_id] = client.app.state.worker_coordinator.submit_tasks("round-1", [_SPEC], _ROUND_TENSORS)
            with _connect(client) as ws:
                _register(ws)
                _receive_assignment(ws)
                _send_result(ws, task_id, frames=[b"not a frame"])
                assert ws.receive_json() == {"type": "result_ack", "task_id": task_id, "status": "rejected"}
                again, _ = _receive_assignment(ws)
                assert again["task_id"] == task_id

    def test_text_where_a_tensor_frame_belongs(self):
        # Row 4, ruling Q4: the pool frees the worker and requeues the named task once per task per round, then
        # leaves the task with the worker until the sweep (cascor's deleted pool did it every time).
        with _client() as client:
            [task_id] = client.app.state.worker_coordinator.submit_tasks("round-1", [_SPEC], _ROUND_TENSORS)
            with _connect(client) as ws:
                _register(ws)
                _receive_assignment(ws)
                for attempt in (1, 2):
                    _send_result(ws, task_id, frames=[])
                    ws.send_json({"type": "heartbeat"})
                    assert ws.receive_json()["error"] == "Expected binary frame for: weights"
                    if attempt == 1:
                        again, _ = _receive_assignment(ws)
                        assert again["task_id"] == task_id
                # The heartbeat that took the text frame's place is not answered; this one is, and nothing follows it.
                ws.send_json({"type": "heartbeat"})
                assert ws.receive_json()["type"] == "heartbeat"
                ws.send_json({"type": "heartbeat"})
                assert ws.receive_json()["type"] == "heartbeat"

    def test_a_manifest_that_is_not_an_object(self):
        # Row 13, ruling Q6: the pool rejects it and requeues the task once at once (cascor's deleted pool refused it
        # and left the task with the worker until the sweep).
        with _client() as client:
            [task_id] = client.app.state.worker_coordinator.submit_tasks("round-1", [_SPEC], _ROUND_TENSORS)
            with _connect(client) as ws:
                _register(ws)
                _receive_assignment(ws)
                _send_result(ws, task_id, manifest=["weights"], frames=[])
                assert ws.receive_json()["status"] == "rejected"
                again, _ = _receive_assignment(ws)
                assert again["task_id"] == task_id

    def test_attachments_over_the_total_budget(self):
        # Row 12, ruling Q5: the pool refuses a result whose frames sum past the budget (cascor's deleted pool had no
        # total budget).
        with _client(remote_workers_max_total_binary_size=16) as client:
            coordinator = client.app.state.worker_coordinator
            [task_id] = coordinator.submit_tasks("round-1", [_SPEC], _ROUND_TENSORS)
            with _connect(client) as ws:
                _register(ws)
                _receive_assignment(ws)
                _send_result(ws, task_id)
                answer = ws.receive_json()
                assert answer == {"type": "error", "error": "Binary attachments exceed total size limit", "timestamp": answer["timestamp"]}
                again, _ = _receive_assignment(ws)
                assert again["task_id"] == task_id

    def test_the_admission_cap_refuses_a_worker_past_it(self):
        with _client(ws_max_connections_global=1) as client:
            with _connect(client) as first:
                _register(first)
                with pytest.raises(WebSocketDisconnect) as refused:
                    with _connect(client) as second:
                        second.receive_json()
                assert refused.value.code == 1013
            # The first session's slot is released when it ends.
            with _connect(client) as third:
                _register(third)

    def test_anomaly_detection_checks_an_accepted_result(self):
        # service-core's detector takes the correlation as its score (row 16).
        with _client(worker_anomaly_detection_enabled=True) as client:
            coordinator = client.app.state.worker_coordinator
            detector = client.app.state.anomaly_detector
            [task_id] = coordinator.submit_tasks("round-1", [_SPEC], _ROUND_TENSORS)
            with _connect(client) as ws:
                worker_id = _register(ws)
                _receive_assignment(ws)
                _send_result(ws, task_id, correlation=1.0)
                assert ws.receive_json()["status"] == "accepted"
                assert len(detector._worker_history[worker_id]) == 1
            # The worker's history goes when it leaves (row 20).
            assert worker_id not in detector._worker_history

    def test_the_worker_list_shows_a_connected_worker(self):
        with _client() as client:
            with _connect(client) as ws:
                worker_id = _register(ws)
                workers = client.get("/v1/workers").json()["data"]["workers"]
                assert [w["worker_id"] for w in workers] == [worker_id]
            assert client.get("/v1/workers").json()["data"]["count"] == 0


@pytest.mark.unit
def test_a_worker_gets_the_assignment_wire_it_speaks():
    """The wire did not change (ruling Q8): the envelope cascor's deleted pool sent, and one frame per round tensor in
    the manifest's order, each ``BinaryFrame.encode`` of the tensor."""
    with _client() as client:
        [task_id] = client.app.state.worker_coordinator.submit_tasks("round-1", [_SPEC], _ROUND_TENSORS)
        with _connect(client) as ws:
            _register(ws)
            msg = ws.receive_json()
            frames = [ws.receive_bytes() for _ in msg["tensor_manifest"]]
    manifest = {name: {"shape": list(arr.shape), "dtype": "float32"} for name, arr in _ROUND_TENSORS.items()}
    assert msg == {"type": "task_assign", "task_id": task_id, "round_id": "round-1", "candidate_index": 7, "candidate_data": _SPEC["candidate_data"], "training_params": _SPEC["training_params"], "tensor_manifest": manifest}
    assert frames == [BinaryFrame.encode(arr) for arr in _ROUND_TENSORS.values()]


@pytest.mark.unit
def test_the_retired_own_pool_is_refused(monkeypatch):
    """Stage 5 deleted cascor's own pool: the default serves the shared pool, and a leftover
    ``JUNIPER_CASCOR_REMOTE_WORKERS_POOL=own`` fails at startup instead of being ignored as a rollback."""
    from api.workers.shared_pool import SharedPoolCoordinator

    monkeypatch.delenv("JUNIPER_CASCOR_REMOTE_WORKERS_POOL", raising=False)
    with TestClient(create_app(Settings(auto_start=False))) as client:
        assert isinstance(client.app.state.worker_coordinator, SharedPoolCoordinator)
    monkeypatch.setenv("JUNIPER_CASCOR_REMOTE_WORKERS_POOL", "own")
    with pytest.raises(ValidationError, match="remote_workers_pool"):
        Settings(auto_start=False)


@pytest.mark.parametrize("reported, expected", [({}, "last"), ({"candidate_weight_selection": "best"}, "best"), ({"candidate_weight_selection": "last"}, "last")])
def test_a_result_carries_the_weight_selection_its_worker_reports(reported, expected):
    """A worker reports which weights it kept; one that reports nothing predates the setting and kept the last (design note §11.6, W10)."""
    from api.workers.shared_pool import CascorWorkerTaskProtocol

    msg = {"type": "task_result", "task_id": "t-1", "candidate_id": 0, "correlation": 0.25, "success": False, "epochs_completed": 0, "tensor_manifest": {}, **reported}

    parsed = CascorWorkerTaskProtocol().parse_result("worker-1", msg, {})

    assert parsed is not None and parsed.result.candidate_weight_selection == expected
