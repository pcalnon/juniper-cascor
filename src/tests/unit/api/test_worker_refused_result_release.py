"""R53-F1 in cascor's own worker pool: a refused result that names its worker's task frees the worker, once per task per round.

The Overtoad's flood-4 rulings S23-Q1 ("Keyed + one retry", 2026-12-12) and S24-Q1 ("Wait, like an unknown id",
2026-12-13), landed in juniper-service-core's pool by juniper-ml#2963 and ported here under ruling S24-Q2.
``_handle_task_result`` refuses a ``task_result`` whose ``tensor_manifest`` has more than
``_MAX_TENSOR_MANIFEST_ENTRIES`` (32) entries before it reads a binary frame, and calls
``WorkerCoordinator.release_refused_result`` with the id the result names. When the coordinator has that task assigned
to the worker, the worker's registry slot holds that task or nothing, and the task was not freed this way before in
the round, the task goes to the tail of the queue and the worker is freed, so the dispatch after the refusal hands it
the next task.

Everything else leaves the worker on its task until the reassignment sweep (120 s by default), a new round or
``cancel_round``, as before: a result that names no task (no ``task_id``, or ``null``; ``submit_result`` does not
call the release), an id of no task (garbled, falsy or unhashable), another task (a late copy of a dropped task, a
finished task, another worker's task), a task whose worker's registry slot holds a different task, and a second
refusal of the same task in the round. The soft result-frame aborts, the sweep, the disconnect path and the refusal of
a ``tensor_manifest`` that is not an object keep their own behavior (juniper-cascor-worker#245); some tests use them to
build the states the release meets. The wrong-worker reject frees nothing (juniper-cascor#793). The schema and tensor
rejects in ``submit_result`` share the release's cap (juniper-cascor#792): one fast requeue per task per round.

The sweep is driven by moving a task's ``dispatched_at`` back and calling ``_check_task_timeouts``, never by waiting.
"""

from __future__ import annotations

import json
import logging
from collections import deque
from threading import Lock

import numpy as np
import pytest
from fastapi import WebSocketDisconnect

from api.websocket import worker_stream as worker_stream_module
from api.websocket.worker_stream import _message_loop
from api.workers.coordinator import WorkerCoordinator
from api.workers.protocol import BinaryFrame
from api.workers.registry import WorkerRegistry

TOO_MANY = worker_stream_module._MAX_TENSOR_MANIFEST_ENTRIES + 1
WEIGHTS = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
HEARTBEAT = {"text": json.dumps({"type": "heartbeat"})}
TOO_MANY_ERROR = f"tensor_manifest has too many entries: {TOO_MANY} > {TOO_MANY - 1}"
_NO_ID = object()


@pytest.fixture
def registry():
    return WorkerRegistry(heartbeat_timeout=30.0)


@pytest.fixture
def coordinator(registry):
    coord = WorkerCoordinator(registry=registry, task_reassignment_timeout=5.0)
    yield coord
    coord.shutdown()


def _submit(coordinator, n, round_id="round-1"):
    tensors = {name: np.zeros(shape, dtype=np.float32) for name, shape in (("candidate_input", (8, 2)), ("y", (8, 1)), ("residual_error", (8, 1)))}
    specs = [{"candidate_index": i, "candidate_data": {"input_size": 2, "activation_name": "sigmoid"}, "training_params": {"epochs": 1}} for i in range(n)]
    return coordinator.submit_tasks(round_id, specs, tensors)


def _envelope(task_id=_NO_ID, *, manifest=None):
    """A ``task_result`` envelope in the worker's shape (one ``weights`` tensor unless ``manifest`` says otherwise)."""
    msg = {"type": "task_result", "candidate_id": 0, "candidate_uuid": "uuid", "correlation": 0.5, "success": True, "epochs_completed": 1, "tensor_manifest": {"weights": {"shape": [4], "dtype": "float32"}} if manifest is None else manifest}
    if task_id is not _NO_ID:
        msg["task_id"] = task_id
    return msg


def _result(task_id=_NO_ID, *, manifest=None):
    return {"text": json.dumps(_envelope(task_id, manifest=manifest))}


def _refused(task_id=_NO_ID):
    """The refused result: more than 32 manifest entries."""
    return _result(task_id, manifest={f"t{i}": {"shape": [1], "dtype": "float32"} for i in range(TOO_MANY)})


def _weights():
    return {"bytes": BinaryFrame.encode(WEIGHTS)}


def _soft_abort(task_id):
    """A result naming ``task_id`` whose frame does not decode: the soft abort (``abort_in_flight_result``), unchanged."""
    return [_result(task_id), {"bytes": b"\x01\x02"}]


class _ScriptedSocket:
    """Frames in order. A callable step runs when it is reached and returns a frame, or ``None`` to go on.

    The end of the script is a disconnect.
    """

    def __init__(self, script):
        self._script = deque(script)
        self.sent: list[dict] = []

    async def send_json(self, message):
        self.sent.append(message)

    async def send_bytes(self, data):
        pass

    async def receive(self):
        while self._script:
            step = self._script.popleft()
            frame = step() if callable(step) else step
            if frame is not None:
                return frame
        raise WebSocketDisconnect(1000)


async def _run(registry, coordinator, script):
    """Run the real message loop for ``w1``: its dispatch on connect, then the script, to the disconnect."""
    socket = _ScriptedSocket(script)
    with pytest.raises(WebSocketDisconnect):
        await _message_loop(socket, "w1", registry, coordinator)
    return socket.sent


def _assigned(sent):
    return [message["task_id"] for message in sent if message.get("type") == "task_assign"]


def _acks(sent):
    return [message for message in sent if message.get("type") == "result_ack"]


def _errors(sent):
    return [message["error"] for message in sent if message.get("type") == "error"]


def _state(registry, coordinator):
    worker = registry.get("w1")
    return {
        "active": worker.active_task_id,
        "failed": worker.tasks_failed,
        "completed": worker.tasks_completed,
        "queued": list(coordinator._unassigned_tasks),
        "assignees": {tid: task.assigned_worker_id for tid, task in coordinator._pending_tasks.items()},
        "fast_reclaims": {tid: task.fast_reclaims for tid, task in coordinator._pending_tasks.items()},
    }


def _sweep(coordinator, task_id):
    """A script step: ``task_id`` overruns the reassignment timeout, and the coordinator's own sweep runs."""

    def step():
        coordinator._pending_tasks[task_id].dispatched_at -= 1000
        coordinator._check_task_timeouts()

    return step


@pytest.mark.unit
class TestARefusedResultNamingItsTaskFreesTheWorker:
    """The refusal frees the worker and requeues the task; the dispatch after it hands over the head of the queue."""

    @pytest.mark.asyncio
    async def test_too_many_entries_frees_the_worker_and_requeues_its_task(self, registry, coordinator):
        """33 entries naming the held task: an error frame, no ack, the task to the tail, and the next task goes out."""
        registry.register("w1", {})
        first, second = _submit(coordinator, 2)

        sent = await _run(registry, coordinator, [_refused(first)])

        assert _errors(sent) == [TOO_MANY_ERROR]
        assert _acks(sent) == []
        assert _assigned(sent) == [first, second]
        assert _state(registry, coordinator) == {
            "active": second,
            "failed": 1,
            "completed": 0,
            "queued": [first],
            "assignees": {first: None, second: "w1"},
            "fast_reclaims": {first: 1, second: 0},
        }

    @pytest.mark.asyncio
    async def test_the_only_task_comes_straight_back_once(self, registry, coordinator):
        """With nothing else queued the requeued task is the head of the queue, so the worker gets it again at once."""
        registry.register("w1", {})
        (first,) = _submit(coordinator, 1)

        sent = await _run(registry, coordinator, [_refused(first)])

        assert _assigned(sent) == [first, first]
        assert _state(registry, coordinator) == {"active": first, "failed": 1, "completed": 0, "queued": [], "assignees": {first: "w1"}, "fast_reclaims": {first: 1}}

    @pytest.mark.asyncio
    async def test_a_task_of_the_next_round_gets_its_own_fast_reclaim(self, registry, coordinator):
        """The cap is per task per round: a worker that spent a task's reclaim gets one for the next round's task."""
        registry.register("w1", {})
        (first,) = _submit(coordinator, 1)
        later: list[str] = []

        sent = await _run(
            registry,
            coordinator,
            [
                _refused(first),  # the reclaim: requeued and handed straight back
                _refused(first),  # the cap: the worker keeps it
                lambda: later.extend(_submit(coordinator, 1, round_id="round-2")),  # the boundary drops it, releases the worker
                HEARTBEAT,  # idle, so the new round's task goes out
                lambda: _refused(later[0]),  # that task's own reclaim
            ],
        )

        (nxt,) = later
        assert _assigned(sent) == [first, first, nxt, nxt]
        state = _state(registry, coordinator)
        assert (state["active"], state["fast_reclaims"], state["failed"]) == (nxt, {nxt: 1}, 3)

    @pytest.mark.asyncio
    async def test_frames_sent_after_a_refusal_are_strays_and_the_round_completes(self, registry, coordinator, caplog, monkeypatch):
        """The 33 declared frames arrive after the release and are logged as strays; the next two results are read in step."""
        registry.register("w1", {})
        first, second = _submit(coordinator, 2)
        monkeypatch.setattr(worker_stream_module.logger, "disabled", False)  # the suite's dictConfig can disable it

        def result_for_the_held_task():
            return _result(registry.get("w1").active_task_id)

        script = [_refused(first), *[_weights() for _ in range(TOO_MANY)], result_for_the_held_task, _weights(), result_for_the_held_task, _weights()]
        with caplog.at_level(logging.WARNING, logger=worker_stream_module.logger.name):
            sent = await _run(registry, coordinator, script)

        assert sum("Unexpected binary frame" in record.getMessage() for record in caplog.records) == TOO_MANY
        assert _acks(sent) == [{"type": "result_ack", "task_id": second, "status": "accepted"}, {"type": "result_ack", "task_id": first, "status": "accepted"}]
        assert coordinator._results_ready.is_set()
        assert (registry.get("w1").tasks_completed, registry.get("w1").tasks_failed) == (2, 1)

    @pytest.mark.asyncio
    async def test_an_empty_slot_after_a_soft_abort_still_frees_once(self, registry, coordinator):
        """A soft abort naming an unknown id empties the worker's registry slot and leaves its task assigned to it.

        The task is still the worker's in the coordinator and the slot holds nothing to take back, so the refusal
        frees it once: requeued and handed straight back. The second refusal waits (the cap holds).
        """
        registry.register("w1", {})
        (first,) = _submit(coordinator, 1)
        seen: list[dict] = []

        sent = await _run(
            registry,
            coordinator,
            [
                *_soft_abort("not-a-task"),  # the slot is emptied; the coordinator still assigns t1 to w1
                lambda: seen.append(_state(registry, coordinator)),
                _refused(first),  # the empty-slot corner: freed, requeued, re-dispatched
                lambda: seen.append(_state(registry, coordinator)),
                _refused(first),  # the cap: the worker keeps it
                lambda: seen.append(_state(registry, coordinator)),
            ],
        )

        emptied, freed, capped = seen
        assert (emptied["active"], emptied["assignees"], emptied["queued"], emptied["failed"]) == (None, {first: "w1"}, [], 1)
        assert freed == {"active": first, "failed": 1, "completed": 0, "queued": [], "assignees": {first: "w1"}, "fast_reclaims": {first: 1}}
        assert capped == freed
        assert _assigned(sent) == [first, first]
        soft_abort_error, *refusals = _errors(sent)
        assert soft_abort_error.startswith("Invalid binary frame for weights")
        assert refusals == [TOO_MANY_ERROR, TOO_MANY_ERROR]


def _rejected(task_id, trigger):
    """A result ``submit_result`` rejects whatever the retry: the validation rejects of juniper-cascor#792."""
    if trigger == "weightless":
        return [_result(task_id, manifest={})]
    value = 500.0 if trigger == "magnitude" else float("nan")
    return [_result(task_id), {"bytes": BinaryFrame.encode(np.full(4, value, dtype=np.float32))}]


@pytest.mark.unit
class TestARejectedResultIsRequeuedOncePerRound:
    """juniper-cascor#792: a result ``submit_result`` rejects is freed and requeued once per task per round, like R53-F1.

    The requeued task carries the same seed and tensors, so the worker returns the same result and it is rejected again.
    The second reject leaves the task with its worker until the reassignment sweep, a new round or ``cancel_round``.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize("trigger", ["magnitude", "nan", "weightless"])
    async def test_a_result_rejected_every_time_comes_back_once_then_waits_for_the_sweep(self, registry, coordinator, trigger):
        registry.register("w1", {})
        (first,) = _submit(coordinator, 1)
        seen: list[dict] = []

        sent = await _run(
            registry,
            coordinator,
            [
                *_rejected(first, trigger),  # the one fast requeue: handed straight back
                *_rejected(first, trigger),  # the cap: the worker keeps it
                *_rejected(first, trigger),
                HEARTBEAT,  # still busy, so the heartbeat dispatches nothing
                lambda: seen.append(_state(registry, coordinator)),
                _sweep(coordinator, first),  # the sweep frees it
                HEARTBEAT,  # idle again: the task goes out once more
                lambda: seen.append(_state(registry, coordinator)),
            ],
        )

        kept, swept = seen
        assert kept == {"active": first, "failed": 1, "completed": 0, "queued": [], "assignees": {first: "w1"}, "fast_reclaims": {first: 1}}
        assert (swept["active"], swept["failed"]) == (first, 2)
        assert _assigned(sent) == [first, first, first]
        assert _acks(sent) == [{"type": "result_ack", "task_id": first, "status": "rejected"}] * 3

    @pytest.mark.asyncio
    async def test_the_rest_of_the_round_goes_out_and_completes(self, registry, coordinator):
        """t1 is always rejected: it goes to the tail once, t2 and t3 are computed and accepted, and t1 then stays put."""
        registry.register("w1", {})
        first, second, third = _submit(coordinator, 3)

        def result_for_the_held_task():
            return _result(registry.get("w1").active_task_id)

        sent = await _run(registry, coordinator, [*_rejected(first, "magnitude"), result_for_the_held_task, _weights(), result_for_the_held_task, _weights(), *_rejected(first, "magnitude"), HEARTBEAT])

        assert _assigned(sent) == [first, second, third, first]
        assert sorted(coordinator._results) == sorted([second, third])
        assert (registry.get("w1").active_task_id, coordinator._unassigned_tasks, coordinator._pending_tasks[first].fast_reclaims) == (first, [], 1)

    @pytest.mark.asyncio
    async def test_the_cap_is_shared_with_the_stream_refusal(self, registry, coordinator):
        """A task the over-32 refusal already requeued once this round is not requeued again by a rejected result."""
        registry.register("w1", {})
        (first,) = _submit(coordinator, 1)

        sent = await _run(registry, coordinator, [_refused(first), *_rejected(first, "magnitude"), HEARTBEAT])

        assert _assigned(sent) == [first, first]
        assert _state(registry, coordinator) == {"active": first, "failed": 1, "completed": 0, "queued": [], "assignees": {first: "w1"}, "fast_reclaims": {first: 1}}


@pytest.mark.unit
class TestARefusedResultThatDoesNotNameItsTaskKeepsIt:
    """Nothing is released: the worker keeps its task, and the dispatch after the result sends nothing."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("refused_by", ["too_many_entries", "submit_result"])
    @pytest.mark.parametrize("task_id", [_NO_ID, None], ids=["absent", "null"])
    async def test_a_result_with_no_task_id_keeps_the_task_until_the_sweep(self, registry, coordinator, refused_by, task_id):
        """Ruling S24-Q1: a result that names no task frees nothing, however often it comes; the sweep frees the worker.

        ``submit_result`` rejects it as an unknown id (``result_ack`` rejected, ``task_id`` null) and does not call the
        release; the stream's refusal calls it, and it finds nothing to release.
        """
        registry.register("w1", {})
        first, second = _submit(coordinator, 2)
        result = [_refused(task_id)] if refused_by == "too_many_entries" else [_result(task_id), _weights()]
        seen: list[dict] = []

        sent = await _run(
            registry,
            coordinator,
            [
                *result,
                *result,  # and again: still nothing to release
                HEARTBEAT,  # still busy, so the heartbeat dispatches nothing
                lambda: seen.append(_state(registry, coordinator)),
                _sweep(coordinator, first),  # the reassignment sweep frees it, as before R53-F1
                HEARTBEAT,  # idle again: the head of the queue goes out
                lambda: seen.append(_state(registry, coordinator)),
            ],
        )

        kept, swept = seen
        assert (kept["active"], kept["queued"], kept["failed"], kept["fast_reclaims"]) == (first, [second], 0, {first: 0, second: 0})
        assert (swept["active"], swept["queued"], swept["failed"]) == (second, [first], 1)
        assert _assigned(sent) == [first, second]
        assert _acks(sent) == ([] if refused_by == "too_many_entries" else [{"type": "result_ack", "task_id": None, "status": "rejected"}] * 2)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("task_id", ["not-a-task", "", 0, False, ["x"], {"task_id": "x"}], ids=["unknown", "empty", "zero", "false", "list", "dict"])
    async def test_an_id_of_no_task_keeps_the_task(self, registry, coordinator, task_id):
        """A garbled, falsy or unhashable id names no task. It is compared by equality, never hashed, so nothing raises."""
        registry.register("w1", {})
        first, second = _submit(coordinator, 2)

        sent = await _run(registry, coordinator, [_refused(task_id)])

        assert _assigned(sent) == [first]
        assert _state(registry, coordinator) == {"active": first, "failed": 0, "completed": 0, "queued": [second], "assignees": {first: "w1", second: None}, "fast_reclaims": {first: 0, second: 0}}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ended_by", ["next_round", "cancel_round"])
    async def test_a_late_copy_from_a_round_that_ended_keeps_the_next_rounds_task(self, registry, coordinator, ended_by):
        """The round ends (the next round's ``submit_tasks``, or ``cancel_round`` and then the next round), the worker's
        heartbeat takes the next round's first task, and the refused copy of the old task leaves that task with it."""
        registry.register("w1", {})
        (first,) = _submit(coordinator, 1)
        later: list[str] = []

        def end_the_round():
            if ended_by == "cancel_round":
                coordinator.cancel_round()
            later.extend(_submit(coordinator, 2, round_id="round-2"))

        sent = await _run(registry, coordinator, [end_the_round, HEARTBEAT, _refused(first)])

        new_first, new_second = later
        assert _assigned(sent) == [first, new_first]
        assert _state(registry, coordinator) == {"active": new_first, "failed": 1, "completed": 0, "queued": [new_second], "assignees": {new_first: "w1", new_second: None}, "fast_reclaims": {new_first: 0, new_second: 0}}

    @pytest.mark.asyncio
    async def test_a_refusal_naming_a_finished_task_keeps_the_current_one(self, registry, coordinator):
        """The first task's result was accepted and the worker holds the second; a refused copy of the first frees nothing."""
        registry.register("w1", {})
        first, second, third = _submit(coordinator, 3)

        sent = await _run(registry, coordinator, [_result(first), _weights(), _refused(first)])

        assert _acks(sent) == [{"type": "result_ack", "task_id": first, "status": "accepted"}]
        assert _assigned(sent) == [first, second]
        state = _state(registry, coordinator)
        assert (state["active"], state["queued"], state["failed"], state["completed"]) == (second, [third], 0, 1)
        assert set(state["fast_reclaims"].values()) == {0}

    @pytest.mark.asyncio
    async def test_a_second_refusal_of_the_same_task_keeps_it_until_the_sweep(self, registry, coordinator):
        """One reclaim per task per round: the second refusal leaves the task with its worker until the sweep frees it."""
        registry.register("w1", {})
        (first,) = _submit(coordinator, 1)
        seen: list[dict] = []

        sent = await _run(
            registry,
            coordinator,
            [
                _refused(first),  # the reclaim: requeued and handed straight back
                _refused(first),  # the second refusal: kept
                HEARTBEAT,  # still busy, so the heartbeat dispatches nothing
                lambda: seen.append(_state(registry, coordinator)),
                _sweep(coordinator, first),  # the sweep frees it, as every such refusal did before R53-F1
                HEARTBEAT,  # idle again: the task goes out once more
                lambda: seen.append(_state(registry, coordinator)),
            ],
        )

        kept, swept = seen
        assert (kept["active"], kept["queued"], kept["failed"], kept["fast_reclaims"]) == (first, [], 1, {first: 1})
        assert (swept["active"], swept["failed"], swept["fast_reclaims"]) == (first, 2, {first: 1})
        assert _assigned(sent) == [first, first, first]

    @pytest.mark.asyncio
    async def test_a_slot_that_holds_another_task_keeps_both(self, registry, coordinator):
        """A soft abort naming an unknown id empties the slot and leaves t1 assigned; the dispatch after it hands the worker t2.

        The refused result names t1, but the slot holds t2: freeing would clear t2's slot, so nothing is released.
        """
        registry.register("w1", {})
        first, second = _submit(coordinator, 2)

        sent = await _run(registry, coordinator, [*_soft_abort("not-a-task"), _refused(first)])

        assert _assigned(sent) == [first, second]
        assert _state(registry, coordinator) == {"active": second, "failed": 1, "completed": 0, "queued": [], "assignees": {first: "w1", second: "w1"}, "fast_reclaims": {first: 0, second: 0}}

    @pytest.mark.asyncio
    async def test_a_tensor_manifest_that_is_not_an_object_keeps_the_task(self, registry, coordinator):
        """The type refusal is no part of R53-F1 (no service-core twin, no ruling): it sends its error and frees nothing."""
        registry.register("w1", {})
        first, second = _submit(coordinator, 2)

        sent = await _run(registry, coordinator, [_result(first, manifest="abc")])

        assert _errors(sent) == ["tensor_manifest must be a JSON object, got str"]
        assert _assigned(sent) == [first]
        assert _state(registry, coordinator) == {"active": first, "failed": 0, "completed": 0, "queued": [second], "assignees": {first: "w1", second: None}, "fast_reclaims": {first: 0, second: 0}}


@pytest.mark.unit
class TestTheReleaseKeysOnTheCoordinatorAndTheSlot:
    """Called directly: the task must be the worker's in the coordinator, and the worker's registry slot must hold it or nothing.

    cascor's coordinator and registry can disagree. A soft abort naming an unknown id, and a disconnect after it, can
    empty or drop the worker's slot while the coordinator still assigns it the task: the release frees there,
    since it takes nothing back. A wrong-worker reject frees nothing (juniper-cascor#793), so the slot keeps its task.
    A soft abort naming another worker's task takes it from that worker, and the slot of a worker that took a second
    task names that task: the release waits
    there, since freeing would take a task from the worker the coordinator gave it to, or clear the other task's slot.
    """

    def test_another_workers_task_frees_nothing(self, registry, coordinator):
        registry.register("w1", {})
        registry.register("w2", {})
        first, second = _submit(coordinator, 2)
        assert coordinator.get_next_assignment("w1") is not None
        assert coordinator.get_next_assignment("w2") is not None

        assert coordinator.release_refused_result("w1", second) == 0
        assert (registry.get("w1").active_task_id, registry.get("w2").active_task_id) == (first, second)
        assert (coordinator._pending_tasks[second].assigned_worker_id, coordinator._unassigned_tasks) == ("w2", [])

        assert coordinator.release_refused_result("w1", first) == 1
        assert (registry.get("w1").active_task_id, coordinator._unassigned_tasks) == (None, [first])

    def test_a_task_only_the_registry_gives_the_worker_frees_nothing(self, registry, coordinator):
        """Built by hand: w1 holds t1, and the registry also has w2 on t1. Releasing it for w2 would take it from w1."""
        registry.register("w1", {})
        registry.register("w2", {})
        (first,) = _submit(coordinator, 1)
        assert coordinator.get_next_assignment("w1") is not None
        assert registry.assign_task("w2", first)

        assert coordinator.release_refused_result("w2", first) == 0
        assert coordinator._pending_tasks[first].assigned_worker_id == "w1"
        assert (registry.get("w1").active_task_id, registry.get("w2").active_task_id, coordinator._unassigned_tasks) == (first, first, [])

    def test_a_task_a_soft_abort_took_from_the_worker_frees_nothing_for_it(self, registry, coordinator):
        """w2's soft-aborted result names w1's t1 and takes it (unchanged behavior); w2 is then handed t1.

        w1's slot still names t1, but the coordinator gives t1 to w2: w1's refused result naming t1 frees nothing.
        """
        registry.register("w1", {})
        registry.register("w2", {})
        (first,) = _submit(coordinator, 1)
        assert coordinator.get_next_assignment("w1") is not None
        coordinator.abort_in_flight_result("w2", first)
        assert coordinator.get_next_assignment("w2") is not None

        assert coordinator.release_refused_result("w1", first) == 0
        assert coordinator._pending_tasks[first].assigned_worker_id == "w2"
        assert (registry.get("w1").active_task_id, registry.get("w2").active_task_id, coordinator._unassigned_tasks) == (first, first, [])

    def test_a_slot_that_holds_another_task_frees_nothing(self, registry, coordinator):
        """Built by hand: t1 stays assigned to w1 after its slot was freed, and w1 took t2. Releasing t1 would clear t2's slot."""
        registry.register("w1", {})
        first, second = _submit(coordinator, 2)
        assert coordinator.get_next_assignment("w1") is not None
        assert registry.complete_task("w1", success=False)
        assert coordinator.get_next_assignment("w1") is not None

        assert coordinator.release_refused_result("w1", first) == 0
        assert (registry.get("w1").active_task_id, registry.get("w1").tasks_failed, coordinator._unassigned_tasks) == (second, 1, [])
        assert (coordinator._pending_tasks[first].assigned_worker_id, coordinator._pending_tasks[second].assigned_worker_id) == ("w1", "w1")

    def test_a_wrong_worker_reject_keeps_the_submitters_slot_and_its_task_frees_once(self, registry, coordinator):
        """juniper-cascor#793: t1 overran and went to w2; w1 had taken t2. w1's valid late result for t1 is a wrong-worker
        reject, which frees nothing: w1's slot keeps t2, and w2 keeps t1. A refused result naming t2 frees it once; after
        w1 takes it back, the cap holds."""
        registry.register("w1", {})
        registry.register("w2", {})
        first, second = _submit(coordinator, 2)
        assert coordinator.get_next_assignment("w1") is not None
        _sweep(coordinator, first)()
        assert coordinator.get_next_assignment("w1") is not None  # w1 takes t2
        assert coordinator.get_next_assignment("w2") is not None  # w2 takes t1
        assert coordinator.submit_result("w1", _envelope(first), {"weights": WEIGHTS}) is False
        assert (registry.get("w1").active_task_id, registry.get("w1").tasks_failed, coordinator._pending_tasks[second].assigned_worker_id) == (second, 1, "w1")
        assert (registry.get("w2").active_task_id, coordinator._pending_tasks[first].assigned_worker_id, coordinator._unassigned_tasks) == (first, "w2", [])

        assert coordinator.release_refused_result("w1", second) == 1
        assert (coordinator._pending_tasks[second].assigned_worker_id, coordinator._unassigned_tasks, registry.get("w1").tasks_failed) == (None, [second], 2)

        assert coordinator.get_next_assignment("w1") is not None
        assert coordinator.release_refused_result("w1", second) == 0
        assert (registry.get("w1").active_task_id, coordinator._pending_tasks[second].fast_reclaims, coordinator._unassigned_tasks) == (second, 1, [])

    def test_the_stale_worker_sweep_requeues_a_task_an_emptied_slot_left_assigned(self, registry, coordinator):
        """A soft abort naming an unknown id empties w1's slot and leaves t1 assigned to it. The stale-worker sweep drops w1
        and requeues t1 at once, by the coordinator's book (stage 1, row 7), so a refused result naming t1 frees nothing."""
        registry.register("w1", {})
        (first,) = _submit(coordinator, 1)
        assert coordinator.get_next_assignment("w1") is not None
        coordinator.abort_in_flight_result("w1", "not-a-task")
        registry.get("w1").last_heartbeat -= 1000
        coordinator._check_stale_workers()
        assert (registry.get("w1"), coordinator._pending_tasks[first].assigned_worker_id, coordinator._unassigned_tasks) == (None, None, [first])

        assert coordinator.release_refused_result("w1", first) == 0
        assert coordinator._unassigned_tasks == [first]

    def test_a_worker_the_registry_dropped_frees_its_task_without_raising(self, registry, coordinator):
        """After a soft abort naming an unknown id empties w1's slot, w1 disconnects: the disconnect path requeues only the
        slot's task (none) and drops w1, so t1 stays assigned to a worker the registry no longer has. Its refused result
        frees t1 (nothing to take back), and the dispatch after it hands the unregistered worker nothing."""
        registry.register("w1", {})
        (first,) = _submit(coordinator, 1)
        assert coordinator.get_next_assignment("w1") is not None
        coordinator.abort_in_flight_result("w1", "not-a-task")
        coordinator.handle_worker_disconnect("w1")
        assert (registry.get("w1"), coordinator._pending_tasks[first].assigned_worker_id) == (None, "w1")

        assert coordinator.release_refused_result("w1", first) == 1
        assert (coordinator._pending_tasks[first].assigned_worker_id, coordinator._unassigned_tasks) == (None, [first])
        assert coordinator.get_next_assignment("w1") is None

    def test_a_finished_task_frees_nothing_even_when_both_books_name_it(self, registry, coordinator):
        """Built by hand: a task the coordinator has finished is never requeued by the release."""
        registry.register("w1", {})
        (first,) = _submit(coordinator, 1)
        assert coordinator.get_next_assignment("w1") is not None
        coordinator._pending_tasks[first].completed = True

        assert coordinator.release_refused_result("w1", first) == 0
        assert (registry.get("w1").active_task_id, coordinator._pending_tasks[first].assigned_worker_id, coordinator._unassigned_tasks) == (first, "w1", [])

    def test_a_task_already_on_the_queue_is_not_queued_twice(self, registry, coordinator):
        """Built by hand: a task that sits on the queue while it is assigned. The release clears the assignment and frees
        the worker, and the queue still holds the task once."""
        registry.register("w1", {})
        (first,) = _submit(coordinator, 1)
        assert coordinator.get_next_assignment("w1") is not None
        coordinator._unassigned_tasks.append(first)

        assert coordinator.release_refused_result("w1", first) == 1
        assert (coordinator._unassigned_tasks, coordinator._pending_tasks[first].assigned_worker_id, registry.get("w1").active_task_id) == ([first], None, None)


class _GenerationLock:
    """Stands in for the coordinator's lock: counts each time a critical section ends, and knows when one is open."""

    def __init__(self):
        self._lock = Lock()
        self.generation = 0
        self.held = False

    def __enter__(self):
        self._lock.acquire()
        self.held = True
        return self

    def __exit__(self, *_exc):
        self.generation += 1
        self.held = False
        self._lock.release()


class _ReleaseProbe(WorkerRegistry):
    """Records the coordinator lock's state at each ``get`` and each ``complete_task(..., success=False)``."""

    def __init__(self):
        super().__init__(heartbeat_timeout=30.0)
        self.lock = None
        self.gets: list[tuple[str, int, bool]] = []
        self.releases: list[tuple[str, int, bool]] = []

    def get(self, worker_id):
        if self.lock is not None:
            self.gets.append((worker_id, self.lock.generation, self.lock.held))
        return super().get(worker_id)

    def complete_task(self, worker_id, success):
        if self.lock is not None and success is False:
            self.releases.append((worker_id, self.lock.generation, self.lock.held))
        return super().complete_task(worker_id, success)


class _QueueProbe(list):
    """The unassigned queue, recording the coordinator lock's state at each append."""

    def __init__(self, items, lock):
        super().__init__(items)
        self.lock = lock
        self.appends: list[tuple[str, int, bool]] = []

    def append(self, item):
        self.appends.append((item, self.lock.generation, self.lock.held))
        super().append(item)


class _PendingProbe(dict):
    """The pending-task map, recording the coordinator lock's state each time the release looks a task up."""

    def __init__(self, items, lock):
        super().__init__(items)
        self.lock = lock
        self.lookups: list[tuple[int, bool]] = []

    def values(self):
        self.lookups.append((self.lock.generation, self.lock.held))
        return super().values()


@pytest.mark.unit
class TestTheReleaseHoldsTheCoordinatorLock:
    def test_the_check_the_count_the_requeue_and_the_release_run_in_one_section(self):
        """Without the lock, or with the check and the release in two sections, a concurrent sweep or new round can change
        the worker's task between them. One thread cannot show that race, so the stand-in lock does: the task lookup, the
        slot read, the requeue and the release must all run while the one section the call opens is held."""
        registry = _ReleaseProbe()
        registry.register("w1", {})
        coordinator = WorkerCoordinator(registry=registry, task_reassignment_timeout=5.0)
        first, second = _submit(coordinator, 2)
        assert coordinator.get_next_assignment("w1") is not None
        lock = _GenerationLock()
        coordinator._lock = lock
        coordinator._unassigned_tasks = _QueueProbe(coordinator._unassigned_tasks, lock)
        coordinator._pending_tasks = _PendingProbe(coordinator._pending_tasks, lock)
        registry.lock = lock
        before = lock.generation

        assert coordinator.release_refused_result("w1", first) == 1

        assert coordinator._pending_tasks.lookups == [(before, True)]
        assert registry.gets == [("w1", before, True)]
        assert coordinator._unassigned_tasks.appends == [(first, before, True)]
        assert registry.releases == [("w1", before, True)]
        assert lock.generation == before + 1
        assert (coordinator._unassigned_tasks, coordinator._pending_tasks[first].fast_reclaims) == ([second, first], 1)
        coordinator.shutdown()
