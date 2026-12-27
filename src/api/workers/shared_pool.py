"""cascor's adapter onto juniper-service-core's worker pool, which serves ``/ws/v1/workers``.

Stage 3 of the worker-pool migration added it beside cascor's own pool, stage 4 made it the default, and
stage 5 deleted cascor's own registry, coordinator and stream, so it is the only pool. The plan is
juniper-ml's ``notes/JUNIPER_2026-12-19_JUNIPER-ECOSYSTEM_CASCOR-WORKER-POOL-MIGRATION-PLAN.md``; the row
numbers below are its §3 table's.

What cascor supplies to the shared pool:

* :class:`CascorWorkerTaskProtocol` (rows 1, 2, 13 and 16): the ``task_assign`` envelope and tensor
  frames exactly as cascor's deleted coordinator built them, so the wire did not change (ruling Q8), and
  cascor's result checks, run in ``parse_result``.
* :class:`SharedPoolCoordinator`: service-core's coordinator with the two calls the cascade makes,
  ``submit_tasks(round_id, tasks, tensors)`` and ``collect_results(timeout)``, kept in cascor's shape, so
  ``CascadeCorrelationNetwork._dispatch_to_remote_workers`` does not change. Each result carries the
  round of the task the coordinator dispatched (ruling Q10).
* :class:`WorkerAdmission` (row 14): cascor's global WebSocket admission cap around every worker session.
"""

import dataclasses
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from fastapi import FastAPI
from juniper_service_core.websocket import attach_worker_pool
from juniper_service_core.workers import ParsedResult, PendingTask, WorkerCoordinator, WorkerRegistry

from api.workers.protocol import BinaryFrame, WorkerProtocol
from cascor_constants.constants_candidates.constants_candidates import _PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION_LAST

logger = logging.getLogger("juniper_cascor.api.workers.shared_pool")

#: The connection bucket and ``connection_established`` channel cascor's dashboards read (row 19, ruling Q9).
WORKERS_ENDPOINT = "workers"


@dataclass
class TaskResult:
    """A validated result from a remote worker, as the cascade reads it."""

    task_id: str
    candidate_id: int
    candidate_uuid: str
    correlation: float
    success: bool
    epochs_completed: int
    activation_name: str
    all_correlations: list[float]
    numerator: float
    denominator: float
    best_corr_idx: int
    tensors: dict[str, np.ndarray]
    error_message: str | None = None
    # ISSUE-319 (defect #4): the round of the task the coordinator dispatched, set by
    # SharedPoolCoordinator.collect_results. The cascade (_dispatch_to_remote_workers) drops a result
    # whose round is not the current one, so a late result cannot leak into a later round.
    round_id: str | None = None
    # The candidate_weight_selection the worker applied, as it reports it. A worker that predates the setting reports
    # none and keeps its candidates' last weights. The cascade refuses a result whose rule is not its pool's (design
    # note 2026-12-24 §11.6, W10).
    candidate_weight_selection: str = _PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION_LAST
    # The candidate patience and convergence threshold the worker built its unit with, as it reports them. None means
    # the worker reported none: it predates the controls, or the task sent none, and its unit used its own defaults
    # (design note 2026-12-24 §11.7).
    candidate_patience: int | None = None
    candidate_convergence_threshold: float | None = None


class CascorWorkerTaskProtocol:
    """service-core's ``WorkerTaskProtocol`` for cascor's candidate-training tasks.

    A task's payload is ``{"candidate_index", "candidate_data", "training_params", "tensors"}``, the round's
    shared tensors included (row 2).
    """

    def build_assignment(self, task: PendingTask) -> tuple[dict[str, Any], list[bytes]]:
        """Build the ``task_assign`` envelope and one frame per tensor, the wire cascor's workers speak."""
        payload = task.payload
        tensor_manifest: dict[str, dict[str, Any]] = {}
        frames: list[bytes] = []
        for tensor_name, arr in payload["tensors"].items():
            tensor_manifest[tensor_name] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
            frames.append(BinaryFrame.encode(arr))
        msg = WorkerProtocol.build_task_assign(
            task_id=task.task_id,
            round_id=task.round_id,
            candidate_index=payload["candidate_index"],
            candidate_data=payload["candidate_data"],
            training_params=payload["training_params"],
            tensor_manifest=tensor_manifest,
        )
        return msg, frames

    def result_attachments(self, msg: dict[str, Any]) -> list[str]:
        """The ``tensor_manifest``'s names, in order; ``[]`` when it is absent or not an object.

        A manifest that is not an object is then refused by :meth:`parse_result`'s schema check, and the
        task is requeued once at once, as any rejected result is (row 13, ruling Q6).
        """
        manifest = msg.get("tensor_manifest", {})
        return list(manifest) if isinstance(manifest, dict) else []

    def parse_result(self, worker_id: str, msg: dict[str, Any], frames: dict[str, bytes]) -> ParsedResult | None:
        """Run cascor's result checks and build its ``TaskResult``; ``None`` rejects the result.

        The checks are cascor's own, in its order: the schema, then each frame's decode (a frame that does not
        decode is a reject here, where cascor's deleted stream aborted the result; row 1), a success without weights,
        then the tensors against the manifest. ``score`` is the correlation and ``duration`` the reported
        training time, the anomaly detector's inputs (row 16).
        """
        task_id = msg.get("task_id")
        schema_errors = WorkerProtocol.validate_task_result(msg)
        if schema_errors:
            logger.warning("Result validation failed for task %s: %s", task_id, schema_errors)
            return None

        tensors: dict[str, np.ndarray] = {}
        for tensor_name, raw_bytes in frames.items():
            try:
                tensors[tensor_name] = BinaryFrame.decode(raw_bytes)
            except ValueError as e:
                logger.warning("Failed to decode binary frame for %s from worker %s: %s", tensor_name, worker_id, e)
                return None

        # A success must carry trained weights, or the cascade would build a candidate from random weights.
        if msg["success"] is True:
            weights = tensors.get("weights")
            if weights is None or getattr(weights, "size", 0) == 0:
                logger.warning("Result for task %s from worker %s claimed success without weights — rejected", task_id, worker_id)
                return None

        manifest = msg.get("tensor_manifest", {})
        if manifest:
            tensor_errors = WorkerProtocol.validate_tensors(tensors, manifest)
            if tensor_errors:
                logger.warning("Tensor validation failed for task %s: %s", task_id, tensor_errors)
                return None

        result = TaskResult(
            task_id=task_id,
            candidate_id=msg["candidate_id"],
            candidate_uuid=msg.get("candidate_uuid", ""),
            correlation=msg["correlation"],
            success=msg["success"],
            epochs_completed=msg["epochs_completed"],
            activation_name=msg.get("activation_name", ""),
            all_correlations=msg.get("all_correlations", []),
            numerator=msg.get("numerator", 0.0),
            denominator=msg.get("denominator", 1.0),
            best_corr_idx=msg.get("best_corr_idx", -1),
            tensors=tensors,
            error_message=msg.get("error_message"),
            candidate_weight_selection=msg.get("candidate_weight_selection", _PROJECT_MODEL_CANDIDATE_WEIGHT_SELECTION_LAST),
            candidate_patience=msg.get("candidate_patience"),
            candidate_convergence_threshold=msg.get("candidate_convergence_threshold"),
        )
        return ParsedResult(success=msg["success"], result=result, score=msg["correlation"], duration=msg.get("training_duration", 0.0))


class SharedPoolCoordinator(WorkerCoordinator):
    """service-core's coordinator, called by the cascade as cascor's deleted coordinator was.

    Only the cascade's two calls take cascor's shape; the stream drives everything else through
    service-core's API unchanged.
    """

    def submit_tasks(self, round_id: str, tasks: list[dict[str, Any]], tensors: dict[str, np.ndarray]) -> list[str]:  # type: ignore[override]
        """Submit one task per spec, each carrying the round's shared ``tensors`` in its payload."""
        return super().submit_tasks(round_id, [{**spec, "tensors": tensors} for spec in tasks])

    def collect_results(self, timeout: float = 120.0) -> list[TaskResult]:  # type: ignore[override]
        """Wait as service-core does; each ``TaskResult`` carries the round of the task the coordinator dispatched."""
        return [dataclasses.replace(collected.result, round_id=collected.round_id) for collected in self.collect_round_results(timeout)]


class WorkerAdmission:
    """service-core's admission hook over cascor's ``WebSocketManager``: the global connection cap (SEC-F19 D4)."""

    def __init__(self, ws_manager: Any) -> None:
        self._ws_manager = ws_manager

    async def admit(self, websocket: Any) -> bool:
        """Reserve a slot before ``accept``; cascor's manager closes the socket itself when it refuses."""
        return await self._ws_manager.try_admit(websocket, endpoint=WORKERS_ENDPOINT, identity=None)

    async def release(self, websocket: Any) -> None:
        """Release the slot ``admit`` reserved."""
        await self._ws_manager.release_admission(identity=None)


def attach_shared_worker_pool(app: FastAPI, settings: Any, ws_manager: Any) -> SharedPoolCoordinator:
    """Build service-core's registry and cascor's :class:`SharedPoolCoordinator`, and wire them onto ``app.state``.

    The ``/ws/v1/workers`` route is mounted by ``create_app``. The optional rate limiter, audit logger and
    worker metrics stay ``app.state`` attributes set by ``api.app._init_worker_security``, which the shared
    stream reads under the same names.
    """
    registry = WorkerRegistry(heartbeat_timeout=settings.remote_workers_heartbeat_timeout)
    coordinator = SharedPoolCoordinator(
        registry,
        CascorWorkerTaskProtocol(),
        task_reassignment_timeout=settings.remote_workers_task_reassignment_timeout,
    )
    attach_worker_pool(
        app,
        registry=registry,
        coordinator=coordinator,
        ws_manager=ws_manager,
        admission=WorkerAdmission(ws_manager),
        endpoint=WORKERS_ENDPOINT,
        max_total_binary_size=settings.remote_workers_max_total_binary_size,
    )
    return coordinator
