"""FastAPI application factory and configuration."""

import asyncio
import importlib.metadata
import ipaddress
import json
import logging
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from juniper_service_core import enforce_auth_posture
from juniper_service_core.websocket import build_worker_router
from pydantic_core import PydanticSerializationError

from api import provenance
from api.lifecycle.manager import _FETCH_PATH_AUTO_START, _TRUNCATABLE_GENERATORS, TrainingLifecycleManager
from api.middleware import RequestBodyLimitMiddleware, SecurityHeadersMiddleware, SecurityMiddleware
from api.models.common import error_response
from api.observability import MetricsAuthMiddleware, PrometheusMiddleware, RequestIdMiddleware, configure_logging, configure_sentry, get_prometheus_app, set_build_info
from api.routes import admin, dataset, decision_boundary, health, history, metrics, network, snapshots, training, workers
from api.secrets import get_secret
from api.security import APIKeyAuth, RateLimiter
from api.settings import Settings, get_settings
from api.websocket.control_stream import control_stream_handler
from api.websocket.manager import WebSocketManager
from api.websocket.training_stream import training_stream_handler
from api.websocket.worker_stream import worker_stream_handler
from api.workers.coordinator import WorkerCoordinator
from api.workers.registry import WorkerRegistry
from api.workers.shared_pool import POOL_SHARED, attach_shared_worker_pool
from cascor_constants.constants_api import _PROJECT_API_CANOPY_DEMO_MODE_DISABLED, _PROJECT_API_CANOPY_HEALTH_CHECK_URL, _PROJECT_API_CANOPY_STARTUP_CHECK_INTERVAL, _PROJECT_API_CANOPY_STARTUP_WAIT_TIMEOUT, _PROJECT_API_JUNIPER_DATA_READY_TIMEOUT, _PROJECT_API_JUNIPER_DATA_URL_DEFAULT, _PROJECT_API_SELF_HEALTH_CHECK_URL_TEMPLATE

# BUG-CC-04: single source of truth for version is pyproject.toml; read at runtime.
try:
    _API_VERSION: str = importlib.metadata.version("juniper-cascor")
except importlib.metadata.PackageNotFoundError:
    _API_VERSION = "0.0.0-dev"

logger = logging.getLogger("juniper_cascor.api")


class NonLoopbackBindError(RuntimeError):
    """Raised at startup when cascor is configured to bind a non-loopback
    interface without a bind attestation (neither a loopback-only host
    publish nor a fronting authenticating proxy attested).

    SEC-F22 / D2 (juniper-ml
    ``notes/JUNIPER_CANOPY_CONTROL_SURFACE_AUTH_AND_NAT_DESIGN_2026-07-03.md``
    §4 Option A / §8 D2). Fail-closed: the process refuses to start rather
    than silently exposing the un-fronted control surface on a public
    interface.
    """


def _is_loopback_host(host: str) -> bool:
    """Return True when ``host`` names a loopback bind target.

    Treats the literal hostname ``localhost`` and every loopback IP literal
    (127.0.0.0/8, ::1, and IPv4-mapped IPv6 forms such as ``::ffff:127.0.0.1``)
    as loopback. A non-IP hostname other than ``localhost`` is treated
    conservatively as NON-loopback (fail-closed) because it may resolve to a
    routable address. The unspecified addresses ``0.0.0.0`` / ``::`` (bind-all)
    are — correctly — NOT loopback.
    """
    h = (host or "").strip().lower()
    if not h:
        # An empty host is bind-all in most servers — treat as non-loopback.
        return False
    if h in {"localhost", "localhost.localdomain"}:
        return True
    # Strip IPv6 brackets and any zone-id before parsing.
    h = h.strip("[]")
    if "%" in h:
        h = h.split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        # Not an IP literal (a hostname); conservatively non-loopback.
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def _cli_option_value(argv: list[str], option: str) -> str | None:
    """Return a CLI option value from ``--name value`` or ``--name=value``."""
    prefix = f"{option}="
    for index, arg in enumerate(argv):
        if arg.startswith(prefix):
            return arg[len(prefix) :]
        if arg == option and index + 1 < len(argv):
            return argv[index + 1]
    return None


def _settings_with_uvicorn_cli_bind(settings: Settings, argv: list[str] | None = None) -> Settings:
    """Overlay uvicorn CLI bind args onto settings for startup guard parity.

    ``uvicorn api.app:create_app --factory --host 0.0.0.0`` is a documented
    operational entry point. Uvicorn consumes ``--host`` itself and does not set
    ``JUNIPER_CASCOR_HOST``, so a guard that only checks ``Settings.host`` would
    see the default loopback host while uvicorn binds a public socket. When the
    factory is invoked from the uvicorn CLI, mirror the CLI bind host/port into a
    transient Settings copy before the lifespan guard runs.
    """
    args = list(sys.argv if argv is None else argv)
    if not any("uvicorn" in arg for arg in args[:2]) and "api.app:create_app" not in args:
        return settings

    updates: dict[str, object] = {}
    host = _cli_option_value(args, "--host")
    if host:
        updates["host"] = host

    port = _cli_option_value(args, "--port")
    if port:
        try:
            updates["port"] = int(port)
        except ValueError:
            logger.warning("Ignoring non-integer uvicorn --port value for bind guard parity: %r", port)

    if not updates:
        return settings
    return settings.model_copy(update=updates)


def enforce_bind_attestation_guard(settings: Settings) -> None:
    """Refuse to start on a non-loopback bind without a bind attestation.

    SEC-F22 / D2 — the symmetric counterpart to the canopy bind-guard. The
    only effective control protecting cascor's un-authenticated control/worker
    WebSocket surface in the containerized stack is the network boundary. This
    guard converts that load-bearing precondition into an enforced invariant
    using the two-flag attestation scheme (identical across canopy / cascor /
    juniper-deploy):

    * Loopback ``host`` (127.0.0.0/8, ::1, localhost, IPv4-mapped loopback)
      -> always start.
    * Non-loopback ``host`` (e.g. ``0.0.0.0``) with EITHER
      ``loopback_publish_attested`` (env
      ``JUNIPER_CASCOR_LOOPBACK_PUBLISH_ATTESTED`` — the port is reachable only
      via a loopback-only host publish) OR ``auth_proxy_attested`` (env
      ``JUNIPER_CASCOR_AUTH_PROXY_ATTESTED`` — a fronting authenticating reverse
      proxy terminates access) -> start, logging a WARNING that names which
      attestation permitted the bind so it is auditable.
    * Non-loopback ``host`` with NEITHER attestation (the default) -> raise
      :class:`NonLoopbackBindError` after a CRITICAL log (fail-closed, loud).
      There is no warning-only mode: an un-attested non-loopback bind always
      hard-fails.

    Called from the application ``lifespan`` startup, before uvicorn binds the
    socket, so a mis-configured bring-up never begins accepting connections.

    Note (deploy roll-out is Overtoad-gated): the container binds
    ``JUNIPER_CASCOR_HOST=0.0.0.0`` behind a loopback host-publish, so enabling
    this guard in the deploy requires setting
    ``JUNIPER_CASCOR_LOOPBACK_PUBLISH_ATTESTED=true`` there — a Phase-1 deploy
    change the platform Overtoad approves separately (design §7 Phase 1).
    """
    host = settings.host
    if _is_loopback_host(host):
        return
    if settings.loopback_publish_attested or settings.auth_proxy_attested:
        if settings.loopback_publish_attested and settings.auth_proxy_attested:
            permitted_by = "JUNIPER_CASCOR_LOOPBACK_PUBLISH_ATTESTED and JUNIPER_CASCOR_AUTH_PROXY_ATTESTED"
        elif settings.loopback_publish_attested:
            permitted_by = "JUNIPER_CASCOR_LOOPBACK_PUBLISH_ATTESTED"
        else:
            permitted_by = "JUNIPER_CASCOR_AUTH_PROXY_ATTESTED"
        logger.warning(
            "cascor is binding a NON-loopback interface (%s:%s) — permitted by %s. The control/worker WebSocket surface has no app-layer auth of its own; this bind is safe only while that attestation holds (a loopback-only host publish and/or a fronting authenticating reverse proxy actually fronts this port). If neither is true it exposes the surface to the whole reachable network (SEC-F22).",
            host,
            settings.port,
            permitted_by,
        )
        return
    logger.critical(
        "REFUSING TO START: cascor is configured to bind a NON-loopback interface (%s:%s) without a bind attestation. The control/worker WebSocket surface has no app-layer authentication of its own — its only effective control is the loopback network boundary (SEC-F22). "
        "Bind 127.0.0.1 (recommended for local/dev), or attest the control that actually protects the port: set JUNIPER_CASCOR_LOOPBACK_PUBLISH_ATTESTED=true when the port is reachable only via a loopback-only host publish, or JUNIPER_CASCOR_AUTH_PROXY_ATTESTED=true when a fronting authenticating reverse proxy terminates access.",
        host,
        settings.port,
    )
    raise NonLoopbackBindError(f"Refusing to bind non-loopback host {host!r} without a bind attestation (set JUNIPER_CASCOR_LOOPBACK_PUBLISH_ATTESTED=true or JUNIPER_CASCOR_AUTH_PROXY_ATTESTED=true) — SEC-F22 bind-guard.")


def _log_startup_task_exception(task: asyncio.Task) -> None:
    """Done-callback that surfaces exceptions from fire-and-forget startup tasks.

    CONC-09 (Phase 3C): without this hook the auto_start_training and
    auto_start_canopy tasks were created with `asyncio.create_task(...)` and
    no saved reference, which (a) made them eligible for garbage collection
    while still pending and (b) meant any exception they raised was logged
    only as the cryptic "Task exception was never retrieved" warning emitted
    by the loop at GC time. The lifespan handler now stores the task in
    `app.state.startup_tasks` AND attaches this callback so any non-cancel
    exception is logged with full traceback at error level the moment the
    task finishes.
    """
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error("Startup task %s failed: %s", task.get_name(), exc, exc_info=exc)


def _register_worker_metrics_collector(
    app: FastAPI,
    settings: Settings,
    worker_registry: WorkerRegistry,
    worker_coordinator: WorkerCoordinator,
) -> None:
    """Register the worker -> Prometheus bridge collector at startup.

    METRICS-MON R5.4-pre: closes the gap flagged by R5.1
    (juniper-deploy#48) and R5.3 (juniper-deploy#46) — heartbeat
    freshness, last-task duration, recent-task p50/p95, and GPU
    utilisation are now exposed on the cascor ``/metrics`` surface for
    two internal SLIs and the operator dashboard. Single-registration
    per R1.4: the collector instance is held on ``app.state`` so the
    shutdown path can unregister it cleanly when the lifespan exits.
    Extracted from the lifespan handler purely for cyclomatic-complexity
    discipline (flake8 C901 budget) — the initialization itself is
    one-shot and unconditional given ``metrics_enabled``.

    Audit-doc §4.2 (2026-05-04): the coordinator is now also wired so
    the collector can emit ``juniper_cascor_pending_tasks`` on each
    scrape. Closes the catalog §4.2 SLI gap and lifts the
    ``CascorPendingTasksSaturated`` alert's ``absent_over_time(...) == 0``
    inertness guard (juniper-deploy/prometheus/alert_rules.yml).
    """
    if not settings.metrics_enabled:
        return

    from prometheus_client import REGISTRY

    from api.workers.metrics import WorkerRegistryCollector

    worker_metrics_collector = WorkerRegistryCollector(
        worker_registry,
        coordinator=worker_coordinator,
    )
    REGISTRY.register(worker_metrics_collector)
    app.state.worker_metrics_collector = worker_metrics_collector
    logger.info("Worker -> Prometheus bridge collector registered")


def _unregister_worker_metrics_collector(app: FastAPI) -> None:
    """Unregister the worker bridge collector at shutdown.

    METRICS-MON R5.4-pre: re-creating the app (test harness, in-process
    restart) without unregistering would trip the prometheus_client
    "duplicated metric" guard. Best-effort: a missing or already-gone
    collector is logged at debug level rather than raised.
    """
    worker_metrics_collector = getattr(app.state, "worker_metrics_collector", None)
    if worker_metrics_collector is None:
        return
    try:
        from prometheus_client import REGISTRY

        REGISTRY.unregister(worker_metrics_collector)
        logger.info("Worker -> Prometheus bridge collector unregistered")
    except Exception as exc:
        logger.debug("Best-effort worker collector unregister failed: %s", exc)


def _init_worker_security(app: FastAPI, settings: Settings, worker_coordinator: WorkerCoordinator) -> None:
    """Initialize optional worker-security subsystems based on feature flags."""
    if settings.worker_rate_limit_enabled:
        from api.workers.security import ConnectionRateLimiter

        app.state.worker_rate_limiter = ConnectionRateLimiter(
            max_connections_per_minute=settings.worker_rate_limit_connections_per_minute,
            burst_size=settings.worker_rate_limit_burst_size,
        )
        logger.info("Worker connection rate limiter enabled")

    if settings.worker_anomaly_detection_enabled:
        if settings.remote_workers_pool == POOL_SHARED:
            # service-core's detector takes the correlation as ``score`` (migration plan row 16), and the
            # shared stream clears a leaving worker's history through the coordinator's property.
            from juniper_service_core.workers import AnomalyDetector as SharedAnomalyDetector

            anomaly_detector = SharedAnomalyDetector(
                min_training_time=settings.worker_anomaly_min_training_time,
                perfect_score_threshold=settings.worker_anomaly_perfect_corr_threshold,
            )
            worker_coordinator.anomaly_detector = anomaly_detector
        else:
            from api.workers.security import AnomalyDetector

            anomaly_detector = AnomalyDetector(
                min_training_time=settings.worker_anomaly_min_training_time,
                perfect_corr_threshold=settings.worker_anomaly_perfect_corr_threshold,
            )
            worker_coordinator._anomaly_detector = anomaly_detector
        app.state.anomaly_detector = anomaly_detector
        logger.info("Worker anomaly detection enabled")

    if settings.worker_audit_logging_enabled:
        from api.workers.audit import AuditLogger

        app.state.audit_logger = AuditLogger()
        logger.info("Worker audit logging enabled")

    if settings.worker_metrics_enabled:
        from api.workers.audit import WorkerMetrics

        app.state.worker_metrics = WorkerMetrics()
        logger.info("Worker metrics collection enabled")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan handler for startup/shutdown."""
    settings: Settings = app.state.settings

    configure_logging(settings.log_level, settings.log_format, "juniper-cascor")

    # SEC-F22 / D2 — refuse to start on a non-loopback bind without a bind
    # attestation (loopback-only host publish OR fronting authenticating
    # proxy), before uvicorn binds the socket or any background thread is
    # spawned. Fail-closed and loud.
    enforce_bind_attestation_guard(settings)

    # SEC-F01 (HO-2): boot-time auth-posture self-check. An empty/placeholder
    # JUNIPER_CASCOR_API_KEYS secret silently disables APIKeyAuth and cascor
    # serves protected routes OPEN behind a healthy health check; make that
    # posture loud here, before serving begins. The intended posture comes
    # from JUNIPER_CASCOR_REQUIRE_AUTH (settings.require_auth; default
    # false): false = loud WARNING only (bare/dev profile), true = a
    # missing/blank key is a boot FAILURE (CRITICAL + AuthPostureError) —
    # set true wherever secrets are provisioned (the composed juniper-deploy
    # stack). Bypass with JUNIPER_SKIP_AUTH_POSTURE_CHECK=1 (logged loudly).
    enforce_auth_posture(
        settings.api_keys,
        require_auth=settings.require_auth,
        service_name="juniper-cascor",
        logger=logger,
    )

    configure_sentry(settings.sentry_dsn, "juniper-cascor", _API_VERSION)
    if settings.metrics_enabled:
        set_build_info("juniper_cascor", _API_VERSION, git_sha=provenance.git_sha(), build_date=provenance.build_date())

    logger.info(f"JuniperCascor API v{_API_VERSION} starting")
    logger.info(f"Listening on {settings.host}:{settings.port}")

    # Create WebSocket manager
    ws_manager = WebSocketManager(
        max_connections=settings.ws_max_connections,
        max_replay_buffer_size=settings.ws_replay_buffer_size,
        send_timeout_seconds=settings.ws_send_timeout_seconds,
        max_connections_per_ip=settings.ws_max_connections_per_ip,  # SEC-03
        max_connections_global=settings.ws_max_connections_global,  # SEC-F19 D4a
        max_connections_per_identity=settings.ws_max_connections_per_identity,  # SEC-F19 D4b
        max_message_size_bytes=settings.ws_max_message_size_bytes,  # GAP-WS-18
        chunk_payload_size_bytes=settings.ws_chunk_payload_size_bytes,  # GAP-WS-18
        emission_summary_interval_sec=settings.ws_emission_summary_interval_sec,  # C3/T5
    )
    ws_manager.set_event_loop(asyncio.get_running_loop())
    app.state.ws_manager = ws_manager
    app.state.settings = settings
    logger.info("WebSocket manager initialized")

    # Create lifecycle manager for training coordination
    lifecycle = TrainingLifecycleManager()
    lifecycle.set_ws_manager(
        ws_manager,
        state_throttle_interval=settings.ws_state_throttle_coalesce_ms / 1000.0,
    )
    app.state.lifecycle = lifecycle
    logger.info("Lifecycle manager initialized")

    # Create worker registry and coordinator for remote WebSocket workers: cascor's own pool, or
    # juniper-service-core's behind cascor's adapter (JUNIPER_CASCOR_REMOTE_WORKERS_POOL).
    if settings.remote_workers_pool == POOL_SHARED:
        worker_coordinator = attach_shared_worker_pool(app, settings, ws_manager)
        worker_registry = app.state.worker_registry
    else:
        worker_registry = WorkerRegistry(heartbeat_timeout=settings.remote_workers_heartbeat_timeout)
        worker_coordinator = WorkerCoordinator(
            registry=worker_registry,
            task_reassignment_timeout=settings.remote_workers_task_reassignment_timeout,
        )
        app.state.worker_registry = worker_registry
        app.state.worker_coordinator = worker_coordinator
    worker_coordinator.start_monitor()
    lifecycle.set_worker_coordinator(worker_coordinator)
    logger.info("Worker registry and coordinator initialized (%s pool)", settings.remote_workers_pool)

    _register_worker_metrics_collector(app, settings, worker_registry, worker_coordinator)

    # Worker Security (Phase 4) — conditionally initialize based on feature flags
    _init_worker_security(app, settings, worker_coordinator)

    # Auto-start companion services (non-containerized mode)
    managed_services: list = []
    app.state.managed_services = managed_services

    if settings.auto_start_data_service:
        from api.service_launcher import start_service

        # CFG-04: Settings field consolidates the JUNIPER_DATA_URL env-var
        # lookup; ``or DEFAULT`` preserves the legacy localhost:8100
        # fallback when neither the canonical nor the prefixed env var
        # is set.
        data_url = settings.juniper_data_url or _PROJECT_API_JUNIPER_DATA_URL_DEFAULT
        logger.info("Auto-start juniper-data service is ENABLED")
        svc = await start_service(
            name="juniper-data",
            command=settings.auto_start_data_service_command,
            health_url=f"{data_url.rstrip('/')}/v1/health",
            env_overrides={"JUNIPER_DATA_HOST": "0.0.0.0"},  # nosec B104 — env override for local dev, not a socket bind
        )
        if svc:
            managed_services.append(svc)
        else:
            logger.error("Failed to auto-start juniper-data service")

    # CONC-09 (Phase 3C): track every fire-and-forget startup task on
    # `app.state.startup_tasks` so the loop keeps a strong reference (the
    # asyncio docs explicitly warn that tasks created by `asyncio.create_task`
    # without a saved reference can be garbage-collected mid-flight) and
    # exceptions are surfaced via a done-callback rather than silently
    # swallowed by the loop. The task list is also drained during shutdown so
    # in-flight auto-start work is cancelled cleanly instead of leaking past
    # the lifespan boundary.
    startup_tasks: list[asyncio.Task] = []
    app.state.startup_tasks = startup_tasks

    if settings.auto_start:
        logger.warning("Auto-start training is ENABLED — this should only be used in demo/dev environments")
        task = asyncio.create_task(_auto_start_training(app, settings), name="auto_start_training")
        task.add_done_callback(_log_startup_task_exception)
        startup_tasks.append(task)

    # Auto-start canopy as background task (waits for cascor to be accepting connections)
    if settings.auto_start_canopy:
        logger.info("Auto-start juniper-canopy is ENABLED (normal mode)")
        task = asyncio.create_task(_auto_start_canopy(app, settings, managed_services), name="auto_start_canopy")
        task.add_done_callback(_log_startup_task_exception)
        startup_tasks.append(task)

    yield

    # CONC-09 (Phase 3C): cancel any startup tasks still running at
    # shutdown so they don't outlive the lifespan and access freshly torn
    # down state. Awaiting with `return_exceptions=True` lets every task
    # finish its CancelledError handling without one bad task masking the
    # others.
    in_flight_startup_tasks = [t for t in getattr(app.state, "startup_tasks", []) if not t.done()]
    if in_flight_startup_tasks:
        logger.info("Cancelling %d in-flight startup task(s) at shutdown", len(in_flight_startup_tasks))
        for task in in_flight_startup_tasks:
            task.cancel()
        await asyncio.gather(*in_flight_startup_tasks, return_exceptions=True)

    _unregister_worker_metrics_collector(app)

    # Shutdown: stop worker coordinator
    worker_coordinator = getattr(app.state, "worker_coordinator", None)
    if worker_coordinator is not None:
        worker_coordinator.shutdown()
        logger.info("Worker coordinator shut down")

    # Shutdown: close all WebSocket connections
    ws_manager = getattr(app.state, "ws_manager", None)
    if ws_manager is not None:
        await ws_manager.close_all()
        logger.info("WebSocket connections closed")

    # Shutdown: clean up lifecycle manager if present. Off the event loop: shutdown()
    # joins a live training thread (bounded, seconds) and the loop must stay free to run
    # the terminal-state broadcasts that thread hands it via run_coroutine_threadsafe.
    # This stanza is the last Python that runs on a SIGTERM stop (uvicorn re-raises the
    # signal with the default disposition once the lifespan returns; atexit never runs),
    # which is why the lifecycle must release the run's resources here rather than later.
    lifecycle = getattr(app.state, "lifecycle", None)
    if lifecycle is not None:
        await asyncio.to_thread(lifecycle.shutdown)
        logger.info("Lifecycle manager shut down")

    # Shutdown: terminate managed companion services (reverse start order)
    managed_services = getattr(app.state, "managed_services", [])
    for svc in reversed(managed_services):
        svc.terminate()
    if managed_services:
        logger.info("Managed companion services terminated")

    logger.info("JuniperCascor API shutting down")


async def _auto_start_training(app: FastAPI, settings: Settings) -> None:
    """Auto-start training sequence: create dataset, network, and begin training.

    Runs as a background asyncio task so the server becomes healthy before
    the auto-start sequence completes. Uses JuniperDataClient to create and
    fetch training data, then uses the lifecycle manager to create a network
    and start training.

    Failures here are still SWALLOWED -- the service must come up healthy
    whether or not the demo run starts, and that is deliberate. What changed
    (2026-09-09, the round-38 follow-ups filed in cascor#624's body) is that a
    swallowed failure now leaves a queryable trace: every give-up path records
    its reason on ``lifecycle._auto_start_failure``, which ``get_status()``
    publishes as ``auto_start_failure``. The record used to be a log line and
    nothing else, so a deployment whose auto-start died served a green
    ``/v1/health`` and a status payload identical to an idle service's.
    """
    # Bound BEFORE the try so every give-up path below -- including one that
    # fails on its first statement -- can record its reason. ``getattr`` with a
    # default rather than a subscript because an absent lifecycle is itself a
    # failure this function has to survive long enough to log.
    lifecycle: TrainingLifecycleManager | None = getattr(app.state, "lifecycle", None)

    def _record_failure(message: str) -> None:
        """Put the reason where ``get_status()`` can see it, then let it be swallowed."""
        if lifecycle is not None:
            lifecycle._auto_start_failure = message

    try:
        from juniper_data_client import JuniperDataClient

        # CFG-04: Settings field consolidates the JUNIPER_DATA_URL env-var
        # lookup; ``or DEFAULT`` preserves the legacy localhost:8100
        # fallback.
        data_url = settings.juniper_data_url or _PROJECT_API_JUNIPER_DATA_URL_DEFAULT
        api_key = get_secret("JUNIPER_DATA_API_KEY")

        client = JuniperDataClient(base_url=data_url, api_key=api_key)

        # Wait for JuniperData service
        logger.info(f"Auto-start: waiting for JuniperData at {data_url}")
        ready = await asyncio.to_thread(client.wait_for_ready, timeout=_PROJECT_API_JUNIPER_DATA_READY_TIMEOUT)
        if not ready:
            not_ready = f"Auto-start failed: JuniperData not ready after {_PROJECT_API_JUNIPER_DATA_READY_TIMEOUT}s at {data_url}"
            logger.error(not_ready)
            _record_failure(not_ready)
            return

        # Create dataset via JuniperData
        dataset_params = json.loads(settings.auto_dataset_params)
        # Forward this deployment's truncation stance to the producer, through
        # the SAME helper the staged path uses so the two cannot drift. Before
        # this, auto-start sent no opt-in at all: a deployment with
        # ``JUNIPER_CASCOR_ALLOW_TRUNCATED_DATASETS=true`` and a truncatable
        # generator still took the producer's 422, and the service came up with
        # no training and a swallowed exception naming a knob that was already on.
        #
        # A DEFAULT, NEVER AN OVERRIDE: an ``allow_truncation`` already present
        # in ``JUNIPER_CASCOR_AUTO_DATASET_PARAMS`` wins, in either polarity, so
        # the operator's third option ("fail the data load completely", expressed
        # by sending ``false``) stays reachable on a flag-on deployment.
        #
        # Which generators accept the opt-in is read from juniper-data's own
        # ``GET /v1/generators`` (APD-CASCOR-008) -- and only if the resolver
        # consults it (flag on, ``auto_dataset_params`` silent), through a short,
        # retry-free client. The resolver runs in a worker thread because that
        # read, when it happens, is blocking I/O.
        #
        # Do not read this as "no startup dependency": auto-start IS a boot-time
        # request. It has already waited for the producer (``wait_for_ready``
        # above), it runs once, and it swallows its failure. If the list cannot be
        # read here the opt-in is WITHHELD for this one request (ruled
        # 2026-09-22), and auto-start never runs again on its own -- the failure
        # recorded below gives auto-start's retry alone: stage the dataset and
        # start training, or restart the service (``_FETCH_PATH_AUTO_START``).
        allow_truncated = bool(settings.allow_truncated_datasets)
        dataset_params, acceptance_source, wire_stance, caller_refused, opt_in_skipped = await asyncio.to_thread(
            TrainingLifecycleManager._resolve_truncation_stance,
            dataset_params,
            generator=settings.auto_dataset,
            allow_truncated=allow_truncated,
            truncatable_generators=_TRUNCATABLE_GENERATORS.reader(JuniperDataClient, source=data_url, api_key=api_key),
        )
        logger.info(f"Auto-start: creating '{settings.auto_dataset}' dataset with params={dataset_params}")
        try:
            result = await asyncio.to_thread(
                client.create_dataset,
                generator=settings.auto_dataset,
                params=dataset_params,
                persist=True,
            )
            dataset_id = result["dataset_id"]
            # Logged BEFORE the download, not after the whole block succeeds: a
            # download that fails still leaves the id of the artifact it failed
            # on in the log, which is the only handle an operator has for asking
            # juniper-data what happened.
            logger.info(f"Auto-start: dataset created — id={dataset_id}")
            # Download training data as numpy arrays
            arrays = await asyncio.to_thread(client.download_artifact_npz, dataset_id)
        except Exception as exc:
            # A 422 here is not a generic outage: the dataset could not be
            # produced in full and this run did not opt in. The shared describer
            # names the knob to turn on THIS side (and tells a caller that sent
            # ``allow_truncation=false`` to re-send the request instead, since a
            # service knob cannot override their own value). Logged at ERROR
            # because it is actionable, recorded because a log line is not a
            # surface, and then swallowed like every other auto-start failure.
            fetch_failure = TrainingLifecycleManager._describe_dataset_fetch_failure(exc, allow_truncated=wire_stance, caller_refused=caller_refused, opt_in_skipped=opt_in_skipped, deployment_flag_on=allow_truncated, fetch_path=_FETCH_PATH_AUTO_START)
            logger.error("Auto-start failed: %s", fetch_failure)
            _record_failure(fetch_failure)
            return

        if lifecycle is None:  # pragma: no cover - a lifespan that reached here without one is a programming error
            raise RuntimeError("Auto-start: app.state.lifecycle is not initialised")

        # Annotate the run with what the producer could NOT deliver, exactly as
        # ``_reload_dataset`` does for a staged run. Without it an auto-started
        # run training on a partial dataset reported ``dataset_shortfall: null``
        # -- indistinguishable over the API from one that got everything it asked
        # for, so its score carried no mark of the data behind it. The log line
        # and the pollable annotation come from one source: ``start_training``
        # logs this annotation once it has bound the tensors below AND a dataset
        # an operator staged meanwhile has had its turn: that staged fetch either
        # replaces this one, and logs its own, or refuses the start. It is NOT
        # logged here: that said a run was training on a partial dataset before
        # the artifact was even converted, and stayed in the log when the
        # artifact was then refused (cascor#678 follow-up, item 8).
        #
        # ``dataset_id`` rides along because the deployment default above can
        # change the params and therefore the content-addressed id; an annotation
        # that does not name its artifact is a claim about an unidentified one.
        #
        # BUILT here, BOUND by ``start_training`` together with the tensors it
        # describes (APD-CASCOR-013: the annotation moves with the data). Written
        # onto the manager before the start below, it would be replaced the moment
        # that start binds this run's tensors -- which it is handed inline, like any
        # caller's. It is also why a sequence that fails between here and the start
        # (a refused or malformed artifact, a network that cannot be built) leaves
        # no annotation behind: it binds no data, so there is nothing to describe.
        meta = result.get("meta") or {}
        dataset_shortfall = TrainingLifecycleManager._build_dataset_shortfall(meta, dataset_id=dataset_id, acceptance_source=acceptance_source)

        # Reuse the manager's ingestion rather than re-reading the keys here. A
        # second, simpler reader is how the two paths drift: this one used to take
        # X_train alone and hand the run NO held-out data at all, so the auto-start
        # demo trained with neither an in-loop signal nor a reportable partition.
        # The shared path also brings the §6a guard ladder and §6.1's refusal.
        #
        # Called on the CLASS, not on ``app.state.lifecycle``: both helpers are
        # static, and binding them to the instance would make this path depend on
        # a collaborator that tests legitimately replace with a double.
        x_train, y_train, x_val, y_val, x_test, y_test = TrainingLifecycleManager._artifact_to_tensors(arrays)
        x_val, y_val, _ = TrainingLifecycleManager._resolve_validation_split(x_val, y_val, x_test, y_test)
        logger.info(f"Auto-start: training data loaded — {x_train.shape[0]} samples, {x_train.shape[1]} features")

        # Create network — infer input/output sizes from training data.
        # C2b / Q1 outcome (c): the ``epochs_max`` seed (``settings.auto_train_epochs``)
        # is gone — the engine never read the attribute (the granular limits do the
        # gating), and ``epochs_max`` is now derived per run from those limits
        # (TrainingLifecycleManager.derive_epochs_cap). The seed's only observable
        # effect was an incoherent ``max_epochs`` on the status surface.
        # ``auto_train_epochs`` remains in Settings as a deprecated no-op for
        # env-var compatibility (see settings.py).
        network_config = json.loads(settings.auto_network)
        network_config.setdefault("input_size", x_train.shape[1])
        network_config.setdefault("output_size", y_train.shape[1] if y_train.dim() > 1 else 1)
        network_info = lifecycle.create_network(**network_config)
        logger.info(f"Auto-start: network created — {network_info['input_size']}x{network_info['output_size']}")

        # Start training. The val pair is the in-loop signal and the test pair the
        # reported partition; passing both is what keeps early stopping off the
        # rows the final score comes from.
        # ``dataset_config`` names what was loaded, for ``current_dataset`` on the
        # status route: the generator and the params actually sent to the producer.
        # ``dataset_shortfall`` is what that fetch could not deliver
        # (APD-CASCOR-013): it travels with the tensors because the start binds
        # the annotation together with the data it describes.
        # ``as_fetch`` because this IS a fetch: the start binds it wholesale, as
        # ``_reload_dataset`` binds one, so a partition the artifact lacks is
        # CLEARED rather than kept from whatever was loaded before. Handed in as
        # inline tensors, a train+val artifact kept an earlier fetch's test -- and
        # with it that fetch's record, so the status said ``dataset_shortfall:
        # null`` while the log said this run was on a partial dataset.
        train_result = lifecycle.start_training(
            X=x_train,
            y=y_train,
            X_val=x_val,
            y_val=y_val,
            X_test=x_test,
            y_test=y_test,
            dataset_config={"dataset_type": settings.auto_dataset, **dict(dataset_params)},
            dataset_shortfall=dataset_shortfall,
            as_fetch=True,
        )
        logger.info(f"Auto-start: training initiated — {train_result}")

    except Exception as exc:
        logger.exception("Auto-start training failed")
        # Recorded as well as logged, and for EVERY remaining failure -- a field
        # named ``auto_start_failure`` that stays None while the failure is only
        # in the log would be the same denial ``dataset_shortfall`` carried
        # before cascor#633. The exception type is kept: the message alone is
        # frequently empty (a bare ``KeyError('meta')`` renders as ``'meta'``).
        _record_failure(f"Auto-start training failed: {type(exc).__name__}: {exc}")


async def _auto_start_canopy(
    app: FastAPI,
    settings: Settings,
    managed_services: list,
) -> None:
    """Start juniper-canopy after juniper-cascor is accepting connections.

    Runs as a background asyncio task. Waits for the cascor API to become
    healthy before launching canopy, so canopy can connect on startup.
    Canopy is always started in normal mode (JUNIPER_CANOPY_DEMO_MODE=false).
    """
    try:
        from api.service_launcher import start_service, wait_for_health

        own_url = _PROJECT_API_SELF_HEALTH_CHECK_URL_TEMPLATE.format(port=settings.port)
        logger.info(f"Auto-start canopy: waiting for cascor at {own_url}")
        ready = await wait_for_health(own_url, timeout=_PROJECT_API_CANOPY_STARTUP_WAIT_TIMEOUT, interval=_PROJECT_API_CANOPY_STARTUP_CHECK_INTERVAL)
        if not ready:
            logger.error(f"Auto-start canopy: cascor did not become healthy in {_PROJECT_API_CANOPY_STARTUP_WAIT_TIMEOUT}s, aborting")
            return

        # CFG-04: Settings field consolidates the JUNIPER_DATA_URL env-var
        # lookup; the resolved value is forwarded to the canopy subprocess
        # via ``JUNIPER_CANOPY_JUNIPER_DATA_URL`` (canopy's prefixed env
        # var). ``or DEFAULT`` preserves the legacy localhost:8100
        # fallback.
        data_url = settings.juniper_data_url or _PROJECT_API_JUNIPER_DATA_URL_DEFAULT
        canopy_env = {
            "JUNIPER_CANOPY_DEMO_MODE": _PROJECT_API_CANOPY_DEMO_MODE_DISABLED,
            "JUNIPER_CANOPY_CASCOR_SERVICE_URL": f"http://localhost:{settings.port}",
            "JUNIPER_CANOPY_JUNIPER_DATA_URL": data_url,
        }

        svc = await start_service(
            name="juniper-canopy",
            command=settings.auto_start_canopy_command,
            health_url=_PROJECT_API_CANOPY_HEALTH_CHECK_URL,
            env_overrides=canopy_env,
        )
        if svc:
            managed_services.append(svc)
        else:
            logger.error("Failed to auto-start juniper-canopy service")

    except Exception:
        logger.exception("Auto-start canopy failed")


def _render_validation_message(errors: list) -> str:
    """Summarise ``RequestValidationError.errors()`` as one human-readable line.

    The structured list stays on ``error.detail``; this is only the prose half,
    so a consumer reading ``error.message`` alone still learns which field failed
    rather than seeing a bare "Invalid request parameters". Mirrors the rendering
    ``juniper-cascor-client._render_error_detail`` performs client-side, so both
    ends of the wire describe a validation failure the same way.

    Defensive by construction: ``errors()`` entries are framework-shaped, but a
    malformed entry must not turn a 422 into a 500 inside the error handler.
    """
    parts: list[str] = []
    for err in errors or []:
        if not isinstance(err, dict):
            continue
        loc = ".".join(str(p) for p in (err.get("loc") or ()))
        msg = str(err.get("msg") or "invalid")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts) or "Invalid request parameters"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        settings: Optional settings override. If not provided,
                  settings are loaded from environment variables.

    Returns:
        Configured FastAPI application instance.
    """
    if settings is None:
        settings = _settings_with_uvicorn_cli_bind(get_settings())

    # Disable interactive API docs when authentication is enabled (production).
    docs_enabled = not settings.api_keys
    app = FastAPI(
        # FastAPI 0.142 added native OpenTelemetry instrumentation (tracing, metrics, logs and
        # operation spans), on by default. This service's observability is Sentry, Prometheus
        # and its own structured logging, so every switch is off, as in juniper-data
        # (juniper-data#454). Before 0.142 the keyword is not a parameter and lands in ``app.extra``.
        telemetry={
            "tracing": False,
            "metrics": False,
            "logs": False,
            "operation_spans": False,
            "auto_configure": False,
        },
        title="JuniperCascor API",
        description="Cascade Correlation Neural Network training service",
        version=_API_VERSION,
        lifespan=lifespan,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )

    app.state.settings = settings

    # Request body size limit
    app.add_middleware(RequestBodyLimitMiddleware)

    # Security headers
    app.add_middleware(SecurityHeadersMiddleware)

    # Security (API key auth + rate limiting)
    api_key_auth = APIKeyAuth(settings.api_keys)
    rate_limiter = RateLimiter(
        requests_per_minute=settings.rate_limit_requests_per_minute,
        enabled=settings.rate_limit_enabled,
    )
    app.add_middleware(SecurityMiddleware, api_key_auth=api_key_auth, rate_limiter=rate_limiter)
    app.state.api_key_auth = api_key_auth

    # Observability middleware
    if settings.metrics_enabled:
        app.add_middleware(PrometheusMiddleware, service_name="juniper-cascor", namespace="juniper_cascor")
    app.add_middleware(RequestIdMiddleware)

    # CORS: only enable when origins are explicitly configured.
    #
    # Registered LAST so it executes OUTERMOST. Starlette's ``add_middleware``
    # prepends, so execution order is the reverse of registration order:
    #
    #   CORS → RequestId → Prometheus → Security → SecurityHeaders
    #        → RequestBodyLimit → routes
    #
    # CORS must sit OUTSIDE SecurityMiddleware. A browser preflight carries no
    # ``X-API-Key``: the browser generates the preflight itself, and
    # author-defined headers ride only on the actual request that follows. So
    # with CORS innermost every preflight to a non-exempt path was answered 401
    # and the browser never issued the real request. Outermost also attaches the
    # CORS headers to error responses (401/429), so a browser can surface the
    # real status instead of an opaque CORS failure.
    allow_credentials = bool(settings.cors_origins) and "*" not in settings.cors_origins

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=allow_credentials,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # REST Routes
    app.include_router(health.router, prefix="/v1")
    app.include_router(network.router, prefix="/v1")
    app.include_router(training.router, prefix="/v1")
    app.include_router(metrics.router, prefix="/v1")
    app.include_router(dataset.router, prefix="/v1")
    app.include_router(decision_boundary.router, prefix="/v1")
    app.include_router(snapshots.router, prefix="/v1")
    app.include_router(workers.router, prefix="/v1")
    app.include_router(admin.router, prefix="/v1")  # Phase 2 P2-1a — experimental-functions gate
    app.include_router(history.router, prefix="/v1")  # Phase 2 P2-2 Follow-up B — dataset_swap event fetch

    # WebSocket Routes
    app.websocket("/ws/training")(training_stream_handler)
    app.websocket("/ws/control")(control_stream_handler)
    if settings.remote_workers_pool == POOL_SHARED:
        app.include_router(build_worker_router(path="/ws/v1/workers"))
    else:
        app.websocket("/ws/v1/workers")(worker_stream_handler)

    # Mount Prometheus metrics endpoint (SEC-16 / POC §3.1: wrap with
    # trusted-IP auth because ASGI sub-app mounts bypass SecurityMiddleware
    # — and ``/metrics`` is now in EXEMPT_PATHS specifically so it can be).
    if settings.metrics_enabled:
        app.mount(
            "/metrics",
            MetricsAuthMiddleware(get_prometheus_app(), settings.metrics_trusted_ips),
        )

    # Exception handlers
    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        """API-09 completion: the 422 path the original migration missed.

        **This is the handler whose absence made "migration complete" false.**
        API-09 wrapped ``HTTPException``, ``ValueError`` and ``Exception``, and its
        own docstring claimed clients "no longer have to parse two error formats".
        They did. ``RequestValidationError`` is **not** a ``ValueError`` subclass
        (its MRO is ``ValidationException -> Exception``), so the ``ValueError``
        handler below could never catch it, and FastAPI *actively installs* its own
        default for it -- this was never passive fallthrough that registering
        ``Exception`` might have covered. Every Pydantic field-validation failure
        therefore returned the raw ``{"detail": [...]}`` while everything else
        returned the envelope.

        The proof was checked into this repo: ``juniper-cascor-client``'s
        ``_handle_response`` sniffs ``body["error"]`` then falls back to
        ``body["detail"]`` (defect-register ``APD-CCLIENT-008``), and
        ``tests/integration/api/test_candidate_pool_invariants.py`` branched on both
        shapes with a comment saying 422 "is untouched by API-09".

        **The per-field list is preserved, not flattened.** ``errors()`` is a list of
        ``{"type", "loc", "msg", ...}`` objects saying *which* field failed and why;
        it goes to ``error.detail`` unmodified, with only a prose summary on
        ``error.message``. ``juniper-data`` recorded the same constraint on
        ``APD-DATA-013``: flattening "would destroy the per-field structure the
        client was just built to consume".

        **No top-level ``detail`` alias, deliberately.** PR 3 dropped that alias
        after its soak window, and reinstating it would not help the only known
        consumer anyway: ``_handle_response`` tests ``body["error"]`` *first*, so an
        un-upgraded client takes the envelope branch regardless. Such a client
        degrades gracefully -- it reads ``error.message`` (prose) instead of the
        list, and neither crashes nor mis-parses.

        Response shape:

        .. code-block:: json

            {
              "status": "error",
              "error": {
                "code": "VALIDATION_ERROR",
                "message": "body.input_size: Field required",
                "detail": [{"type": "missing", "loc": ["body", "input_size"], ...}]
              },
              "meta": {"timestamp": ..., "version": ...}
            }
        """
        errors = jsonable_encoder(exc.errors())
        logger.debug("Request validation failed: %s", errors)
        return JSONResponse(
            status_code=422,
            content=error_response(
                "VALIDATION_ERROR",
                _render_validation_message(errors),
                detail=errors,
            ),
        )

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        # ``PydanticSerializationError`` subclasses ValueError, but it is a SERVER
        # fault: the app failed to serialise its own response. Reporting it as 400
        # misattributes our defect to the caller, hides it from 5xx alerting, and
        # replaces the diagnostic with "Invalid request parameters". Classify it as
        # the 500 it is, and log at exception level so the traceback survives.
        #
        # ``coerce_native_scalars`` (api/models/common.py) pre-empts the common
        # numpy-scalar case inside ``success_response``; this catches every other
        # serialisation fault, which that helper by construction cannot.
        if isinstance(exc, PydanticSerializationError):
            logger.exception("Response serialization failed")
            return JSONResponse(
                status_code=500,
                content=error_response("INTERNAL_ERROR", "Internal server error"),
            )
        logger.debug("Validation error: %s", exc)
        return JSONResponse(
            status_code=400,
            content=error_response("VALIDATION_ERROR", "Invalid request parameters"),
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        """API-09 (PR 3 completed the ``HTTPException`` half; the 422 path landed later).

        Wraps every ``raise HTTPException(...)`` in cascor's API
        routes into the project's standard ``ResponseEnvelope`` /
        ``ErrorResponse`` shape.

        **Historical accuracy note.** This docstring previously said
        "migration complete after PR 3" and that clients "no longer
        have to parse two error formats". Both were false for three
        months: PR 3 covered ``HTTPException``, ``ValueError`` and
        ``Exception``, but never ``RequestValidationError``, so every
        Pydantic field-validation 422 kept returning FastAPI's raw
        ``{"detail": [...]}``. Clients did still parse two formats --
        ``juniper-cascor-client`` carried the sniff as defect-register
        ``APD-CCLIENT-008``. The gap is closed by
        ``request_validation_handler`` above; the claim is now true, and
        is stated here as history rather than silently corrected. See
        ``notes/API_09_ERROR_ENVELOPE_MIGRATION_DESIGN_2026-05-21.md``
        for the full migration history.

        Response shape (final, post-PR-3):

        .. code-block:: json

            {
              "status": "error",
              "error": {
                "code": "HTTP_404",
                "message": "No network loaded",
                "detail": null
              },
              "meta": {"timestamp": ..., "version": ...}
            }

        The PR 1 → PR 3 deprecation window also emitted a top-level
        ``"detail"`` alias of ``error.message`` so pre-migration
        consumers (notably ``juniper-cascor-client`` before commit
        b0a636a3, 2026-02-21) kept working unchanged. PR 3 dropped
        the alias after juniper-cascor-client #59 pinned the
        envelope-aware parser and the design-doc-mandated soak
        window completed.

        Headers attached to the ``HTTPException`` (e.g.
        ``WWW-Authenticate`` on 401, ``Retry-After`` on 429) are
        preserved via ``headers=exc.headers`` to match FastAPI's
        default-handler behavior; stripping them would be a
        regression for downstream HTTP semantics.

        ``error.code`` uses the string form ``"HTTP_NNN"`` rather
        than the bare integer to (a) match the existing
        ``ErrorDetail.code: str`` schema in
        ``api/models/common.py`` (Pydantic v2 strict mode does not
        coerce ``int -> str``), (b) match the existing in-use
        semantic codes (``VALIDATION_ERROR``, ``INTERNAL_ERROR``),
        and (c) preserve the future migration path to richer
        semantic codes (``NETWORK_NOT_FOUND``, etc. — tracked as
        API-09b in the design doc's out-of-scope section) without
        any schema change.
        """
        # Starlette's ``HTTPException.__init__`` auto-fills ``detail``
        # with ``HTTPStatus(status_code).phrase`` when the caller
        # doesn't pass one, so ``exc.detail`` is normally a string by
        # the time we get here. ``str()`` defends against future
        # subclasses that might return non-str detail objects.
        #
        # API-09b (first use: D-B's snapshot error taxonomy): a route may instead pass
        # ``detail={"code": "SEMANTIC_CODE", "message": "..."}`` when the caller needs a
        # machine-readable discriminator that ``HTTP_NNN`` cannot express — two
        # different failures sharing one status code, or one failure whose meaning
        # clients must branch on without string-matching prose. String details are
        # untouched, so every existing route keeps its exact shape.
        detail = exc.detail
        if isinstance(detail, dict) and "message" in detail:
            code = str(detail.get("code") or f"HTTP_{exc.status_code}")
            message = str(detail["message"])
        else:
            code = f"HTTP_{exc.status_code}"
            message = str(detail)
        envelope = error_response(
            code=code,
            message=message,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=envelope,
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception")
        return JSONResponse(
            status_code=500,
            content=error_response("INTERNAL_ERROR", "Internal server error"),
        )

    return app
