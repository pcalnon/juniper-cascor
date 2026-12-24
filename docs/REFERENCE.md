# Technical Reference — juniper-cascor

**Project**: juniper-cascor — Cascade Correlation Neural Network backend
**Author**: Paul Calnon
**License**: MIT License
**Last Updated**: 2026-12-14

Reference material relocated **verbatim** out of `AGENTS.md` under the shared-session-memory plan
(juniper-ml plan §P5 step e, Tier A). `AGENTS.md` is loaded into every session; this file is read on
demand. Nothing here was rewritten — each section carries a provenance line naming where it came
from.

**Hazards are deliberately NOT here.** Sections carrying directives whose *non-application destroys
work* were left resident in `AGENTS.md` rather than relocated — `## CI/CD Pipelines` and
`## Middleware Stack` were both excluded from this cut for that reason.

See also [`docs/INDEX.md`](INDEX.md), the documentation index for this repository.

---

## Table of Contents

- [Directory Structure Reference](#directory-structure-reference)
- [REST API Reference](#rest-api-reference)
- [WebSocket Protocol Reference](#websocket-protocol-reference)
- [Core Components Reference](#core-components-reference)
- [Constants Configuration Reference](#constants-configuration-reference)
- [Documentation Files Reference](#documentation-files-reference)
- [Key Dependencies Reference](#key-dependencies-reference)
- [Running Tests Locally](#running-tests-locally)
- [Further Reading](#further-reading)

---

## Directory Structure Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

```text
juniper-cascor/
├── src/                              # Application source code
│   ├── main.py                       # CLI entry point (standalone training)
│   ├── server.py                     # FastAPI server entry point
│   ├── __init__.py
│   ├── api/                          # FastAPI REST/WebSocket service layer
│   │   ├── app.py                    #   Application factory with lifespan
│   │   ├── settings.py               #   Pydantic-based configuration
│   │   ├── security.py               #   API key auth and rate limiting
│   │   ├── middleware.py             #   Security headers, body limits, auth
│   │   ├── observability.py          #   Logging, Prometheus, Sentry, request IDs
│   │   ├── service_launcher.py       #   Auto-start companion services
│   │   ├── secrets.py                #   Docker secrets file loader
│   │   ├── lifecycle/                #   Training lifecycle management
│   │   │   ├── manager.py            #     TrainingLifecycleManager
│   │   │   ├── monitor.py            #     TrainingMonitor (metrics/callbacks)
│   │   │   └── state_machine.py      #     TrainingStateMachine
│   │   ├── routes/                   #   REST API endpoint handlers
│   │   │   ├── health.py             #     Health and readiness probes
│   │   │   ├── network.py            #     Network CRUD and inspection
│   │   │   ├── training.py           #     Training control
│   │   │   ├── dataset.py            #     Dataset metadata and arrays
│   │   │   ├── decision_boundary.py  #     Decision boundary visualization
│   │   │   ├── metrics.py            #     Prometheus metrics endpoint
│   │   │   ├── snapshots.py          #     Network snapshot management
│   │   │   └── workers.py            #     Remote worker registry
│   │   ├── websocket/                #   WebSocket real-time channels
│   │   │   ├── manager.py            #     WebSocketManager (connections, broadcast)
│   │   │   ├── control_stream.py     #     /ws/control (training commands)
│   │   │   ├── training_stream.py    #     /ws/training (metrics stream)
│   │   │   ├── worker_stream.py      #     /ws/v1/workers (remote worker protocol)
│   │   │   └── messages.py           #     Message builders
│   │   ├── workers/                  #   Remote WebSocket worker system
│   │   │   ├── registry.py           #     WorkerRegistry (pool management)
│   │   │   ├── coordinator.py        #     WorkerCoordinator (task dispatch)
│   │   │   ├── protocol.py           #     Wire protocol (JSON + binary)
│   │   │   ├── security.py           #     Worker authentication
│   │   │   └── audit.py              #     Worker audit logging
│   │   └── models/                   #   Pydantic request/response models
│   │       ├── common.py             #     ResponseEnvelope, ErrorResponse
│   │       ├── health.py             #     ReadinessResponse
│   │       ├── network.py            #     NetworkCreateRequest
│   │       └── training.py           #     TrainingStartRequest, TrainingParamUpdateRequest
│   ├── cascade_correlation/          # Core CasCor neural network
│   │   ├── cascade_correlation.py    #   CascadeCorrelationNetwork class
│   │   ├── cascade_correlation_config/
│   │   │   └── cascade_correlation_config.py  # Network configuration dataclass
│   │   └── cascade_correlation_exceptions/
│   │       └── cascade_correlation_exceptions.py  # Custom exceptions
│   ├── candidate_unit/               # Candidate hidden unit training
│   │   └── candidate_unit.py         #   CandidateUnit, ActivationWithDerivative
│   ├── parallelism/                  # Distributed task scheduling and BLAS thread width
│   │   ├── blas_threads.py           #   configure_blas_threads (default width 2; CLI and service)
│   │   └── task_distributor.py       #   TaskDistributor (local-first policy)
│   ├── spiral_problem/               # Two-spiral classification problem
│   │   ├── spiral_problem.py         #   SpiralProblem orchestration
│   │   ├── data_provider.py          #   Spiral data generation
│   │   └── check.py                  #   Validation utilities
│   ├── snapshots/                    # Network serialization
│   │   ├── snapshot_serializer.py    #   Serialize/deserialize networks
│   │   ├── snapshot_common.py        #   Shared snapshot utilities
│   │   ├── snapshot_utils.py         #   Helper functions
│   │   └── snapshot_cli.py           #   CLI for snapshot management
│   ├── cascor_constants/             # Configuration constants
│   │   ├── constants.py              #   Master constants file
│   │   ├── constants_activation/     #   Activation function definitions
│   │   ├── constants_candidates/     #   Candidate training parameters
│   │   ├── constants_model/          #   Network architecture parameters
│   │   ├── constants_logging/        #   Logging configuration
│   │   ├── constants_problem/        #   Problem-specific settings
│   │   └── constants_hdf5/           #   Serialization paths
│   ├── cascor_plotter/               # Visualization
│   │   └── cascor_plotter.py
│   ├── log_config/                   # Logging system
│   │   ├── log_config.py             #   LogConfig (logger configuration)
│   │   └── logger/
│   │       └── logger.py             #   Logger wrapper with color support
│   ├── remote_client/                # HTTP client for API interaction
│   │   └── remote_client.py
│   ├── profiling/                    # Performance analysis
│   │   ├── memory.py                 #   Memory profiling
│   │   ├── deterministic.py          #   cProfile profiling
│   │   └── logging_utils.py          #   Profiling log helpers
│   ├── utils/                        # General utilities
│   │   └── utils.py
│   └── tests/                        # Test suite
│       ├── conftest.py               #   Fixtures and configuration (pytest settings: pyproject.toml)
│       ├── scripts/
│       │   ├── run_tests.bash        #   Test runner
│       │   └── run_benchmarks.bash   #   Benchmark runner
│       ├── helpers/                  #   Test helper utilities
│       ├── mocks/                    #   Test mock objects
│       ├── unit/                     #   Unit tests (70+ files)
│       │   └── api/                  #   API unit tests (30+ files)
│       ├── integration/              #   Integration tests
│       │   └── api/                  #   API integration tests
│       └── performance/              #   Performance benchmarks
├── conf/                             # Configuration files
│   ├── logging_config.yaml           #   Logging configuration
│   ├── docker-compose.yaml           #   Docker Compose (deprecated, use juniper-deploy)
│   ├── conda_environment.yaml        #   Conda environment definition
│   ├── requirements.txt              #   pip requirements
│   └── *.conf                        #   Shell configuration files
├── docs/                             # User documentation
│   ├── INDEX.md                      #   Documentation navigation
│   ├── DOCUMENTATION_OVERVIEW.md     #   Standards and usage guide
│   ├── DEVELOPER_CHEATSHEET.md       #   Quick-reference for developers
│   ├── USER_MANUAL.md
│   ├── ENVIRONMENT_SETUP.md
│   ├── api/                          #   API reference and schemas
│   ├── ci_cd/                        #   CI/CD pipeline documentation
│   ├── install/                      #   Installation guides
│   ├── overview/                     #   Architecture and constants guides
│   ├── source/                       #   Source code documentation
│   └── testing/                      #   Testing guides
├── notes/                            # Development documentation
│   ├── history/                      #   Archived development notes (50+ files)
│   ├── prompts/                      #   Archived Claude Code session prompts
│   ├── pull_requests/                #   PR documentation
│   ├── setup_config_guides/          #   Setup and configuration guides
│   └── templates/                    #   Document templates
├── scripts/                          # Automation scripts
│   ├── check_doc_links.py            #   Documentation link checker
│   ├── generate_dep_docs.sh          #   Dependency documentation generator
│   └── tls/
│       └── generate_certs.bash       #   TLS certificate generation
├── util/                             # Shell utility scripts
│   ├── juniper_cascor.bash           #   Main launcher
│   ├── run_all_tests.bash            #   Test runner
│   ├── profile_training.bash         #   py-spy profiler
│   ├── get_code_stats.bash           #   Code statistics
│   └── (30+ additional utility scripts)
├── data/                             # Spiral datasets (.pt files)
├── dist/                             # Build artifacts
├── .github/                          # GitHub configuration
│   ├── workflows/
│   │   ├── ci.yml                    #   Main CI pipeline
│   │   ├── golden-regression.yml     #   WS-6 OUT-12 golden / snapshot gate (serial)
│   │   ├── conformance.yml           #   WS-6 OUT-13 model-core conformance gate (serial)
│   │   ├── ci-protocol.yml           #   Path-filtered CI for juniper-cascor-protocol
│   │   ├── ci-cascor-model.yml       #   CI for juniper-cascor-model (every PR; job-level path scoping; required gate)
│   │   ├── scheduled-tests.yml       #   Scheduled test runs
│   │   ├── publish.yml               #   PyPI publish (juniper-cascor, tag v*)
│   │   ├── publish-protocol.yml      #   PyPI publish (juniper-cascor-protocol)
│   │   ├── publish-cascor-model.yml  #   PyPI publish (juniper-cascor-model)
│   │   ├── lockfile-update.yml       #   Dependency lockfile updates
│   │   ├── codeql.yml                #   CodeQL semantic SAST (Python; REQUIRED check)
│   │   ├── security-scan.yml         #   Scheduled Bandit + pip-audit
│   │   ├── sequence-safety.yml       #   Per-PR compositional-loss screens (REQUIRED check, standalone)
│   │   └── main-verify.yml           #   Post-merge compositional-loss net (catch-up base + stable-title issue)
│   ├── CODEOWNERS                    #   Code ownership rules
│   └── dependabot.yml                #   Dependency update automation
├── .serena/memories/                 # Serena MCP server context
├── pyproject.toml                    # Package metadata and tool configuration
├── Dockerfile                        # Multi-stage production container
├── requirements.lock                 # Pinned dependency lockfile
├── .env.example                      # Environment variable template
├── .pre-commit-config.yaml           # Pre-commit hook configuration
├── AGENTS.md                         # This file
├── CHANGELOG.md                      # Release changelog
├── README.md                         # Project overview
└── LICENSE                           # MIT License
```

---

---

## REST API Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

The juniper-cascor service exposes a versioned REST API at the `/v1/` prefix. All responses use the `ResponseEnvelope` wrapper pattern.

### Health Endpoints

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/v1/health` | No | Simple status check |
| `GET` | `/v1/health/live` | No | Kubernetes liveness probe |
| `GET` | `/v1/health/ready` | No | Readiness probe with dependency checks |

### Network Management

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `POST` | `/v1/network` | Yes | Create new network with configuration (409 while STARTED / PAUSED / REPLAYING / INVESTIGATING) |
| `GET` | `/v1/network` | Yes | Get current network info |
| `DELETE` | `/v1/network` | Yes | Delete current network (409 while STARTED / PAUSED / REPLAYING / INVESTIGATING) |
| `GET` | `/v1/network/topology` | Yes | Network topology for visualization |
| `GET` | `/v1/network/stats` | Yes | Weight statistics |

### Training Control

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `POST` | `/v1/training/start` | Yes | Start training (inline data or dataset generator) |
| `POST` | `/v1/training/stop` | Yes | Stop training (409 while INVESTIGATING / REPLAYING) |
| `POST` | `/v1/training/pause` | Yes | Pause training |
| `POST` | `/v1/training/resume` | Yes | Resume paused training |
| `POST` | `/v1/training/reset` | Yes | Reset training state |
| `GET` | `/v1/training/status` | Yes | Get current training status |
| `GET` | `/v1/training/params` | Yes | Get training parameters |
| `PATCH` | `/v1/training/params` | Yes | Update runtime parameters (typed `InvalidCandidatePoolError` → 422, other `ValueError` → 404) |
| `POST` | `/v1/training/dataset` | Yes | Stage canopy-dialect dataset config for next start |
| `DELETE` | `/v1/training/dataset` | Yes | Cancel staged dataset config |
| `GET` | `/v1/training/dataset/pending` | Yes | Read staged dataset config (or `null`) |
| `POST` | `/v1/training/dataset/live` | Yes | In-flight live dataset swap (experimental gate) |

### Dataset & Visualization

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/v1/dataset` | Yes | Dataset metadata |
| `GET` | `/v1/dataset/data` | Yes | Dataset arrays for visualization |
| `GET` | `/v1/decision-boundary` | Yes | Decision boundary visualization |

### Snapshots

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/v1/snapshots` | Yes | List network snapshots |
| `POST` | `/v1/snapshots` | Yes | Save network snapshot |
| `GET` | `/v1/snapshots/{snapshot_id}` | Yes | Get metadata for a specific snapshot |
| `POST` | `/v1/snapshots/{snapshot_id}/restore` | Yes | Restore a network from a snapshot |

### Workers

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/v1/workers` | Yes | Remote worker registry status |
| `GET` | `/v1/workers/stats` | Yes | Aggregate worker statistics |
| `GET` | `/v1/workers/{worker_id}` | Yes | Get details for a specific worker |

### Metrics

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/v1/metrics` | No | Prometheus metrics (if enabled) |
| `GET` | `/v1/metrics/history` | Yes | Training metrics history |

### Request/Response Models

| Model | Module | Purpose |
|-------|--------|---------|
| `ResponseEnvelope` | `api.models.common` | Standard response wrapper (status, data, error) |
| `ErrorResponse` | `api.models.common` | Error detail model |
| `NetworkCreateRequest` | `api.models.network` | Network creation parameters |
| `TrainingStartRequest` | `api.models.training` | Training start parameters (data source, config); nested `InlineDataset` rejects train/val length mismatches and half-specified val splits at the request boundary (`422`) |
| `TrainingParamUpdateRequest` | `api.models.training` | Runtime parameter update |
| `ReadinessResponse` | `api.models.health` | Readiness with dependency status |

---

---

## WebSocket Protocol Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

Three WebSocket channels provide real-time communication.

### `/ws/control` -- Training Command Channel

- **Direction**: Client to server
- **Authentication**: X-API-Key header
- **Purpose**: Send training commands (start, stop, pause, resume, reset)
- **Message format**: JSON command messages (must be a JSON **object**)
- **Non-object JSON**: In-band `invalid_message` ack (`Invalid JSON: expected object`); the recv loop continues and the connection stays open (parity with `/ws/training`'s `isinstance(msg, dict)` guard). Malformed JSON (parse failure) still closes with `1003`.
- **Handler**: `api.websocket.control_stream.control_stream_handler()`

### `/ws/training` -- Metrics Stream

- **Direction**: Server to client (broadcast)
- **Authentication**: X-API-Key header
- **Purpose**: Real-time training metrics, epoch-end events, cascade additions, candidate progress
- **Message format**: JSON metrics messages
- **Handler**: `api.websocket.training_stream.training_stream_handler()`

### `/ws/v1/workers` -- Remote Worker Protocol

- **Direction**: Bidirectional (machine-to-machine)
- **Authentication**: API key; rejects browser Origin headers
- **Purpose**: Worker registration, heartbeat, task assignment, result collection
- **Message format**: JSON envelope + binary numpy frames (up to 100MB)
- **Handler**: `api.websocket.worker_stream.worker_stream_handler()`

### WebSocketManager

- Thread-safe broadcasting via `asyncio.run_coroutine_threadsafe()`
- Connection lifecycle management with bounded limit (default: 50)
- Automatic heartbeat/keepalive
- `/ws/control` per-identity admission uses `ws_identity_key` (`src/api/websocket/manager.py`): a truncated (16-char) per-process HMAC-SHA256 of the **stripped** `X-API-Key`. Blank / whitespace-only keys return `None` (anonymous) so they cannot collapse onto one shared SEC-F19 D4b identity bucket -- those callers rely on the global and per-IP caps only.
- Broadcast fault isolation (F-CASCOR-004): a message that cannot be serialized is refused once, before seq assignment and fan-out -- ERROR log, `unserializable_messages_total` +1, skipped, nobody dropped (`_refuse_unserializable`). A send that raises or times out drops only that subscriber and **closes** it with `1011` as well as forgetting it (`_close_dropped_subscriber`). The broadcast waits at most the send timeout for the close, via `asyncio.wait`, which neither cancels it nor shields it: a timed-out `wait_for(shield(...))` makes Python 3.14 report the close's later failure as an asyncio ERROR. `disconnect()` alone never closed a socket. After the server's close, the `/ws/training` receive loop drains until the disconnect (`_drain_until_disconnect`), because uvicorn's sans-I/O protocol drops a close frame that is still waiting on a full write buffer if the app returns first. Never "fix" a serialization failure with `default=str`: the producer must emit plain Python types.

### Defensive numeric settings (`_numeric_setting`)

`/ws/training` and `/ws/control` read heartbeat (and control idle) timeouts through `_numeric_setting(obj, name, fallback)` before `asyncio.sleep` / `asyncio.wait_for`.

- Attributes: `ws_heartbeat_interval_sec`, `ws_heartbeat_pong_timeout_sec`, and (control only) `ws_control_idle_timeout_sec`.
- Only real `int`/`float` values are accepted; `None`, missing attributes, strings, and `MagicMock` stubs fall back (`30` / `10` / the process `Settings.ws_control_idle_timeout_sec`, default `120`).
- Prevents non-numeric leaks from raising `TypeError` and tearing down the heartbeat/idle loops when tests stub `app.state.settings`.
- Details: [`docs/api/JUNIPER_CASCOR_API_REFERENCE.md`](../docs/api/JUNIPER_CASCOR_API_REFERENCE.md) § Defensive numeric settings.

---

---

## Remote Worker System Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

Distributed candidate training via WebSocket workers.

| Component | Module | Purpose |
|-----------|--------|---------|
| `WorkerRegistry` | `api.workers.registry` | Worker pool management (register, deregister, health) |
| `WorkerCoordinator` | `api.workers.coordinator` | Task dispatch, monitoring, result collection |
| Worker Protocol | `api.workers.protocol` | Wire format: JSON envelope + binary numpy frames |
| Worker Security | `api.workers.security` | Authentication, token management |
| Worker Audit | `api.workers.audit` | Audit logging for worker operations |

**Worker Lifecycle**:

1. Worker connects via `/ws/v1/workers` with API key
2. Worker sends `register` with `worker_id` + `capabilities` (CPU/GPU, pool size)
3. Server validates `worker_id` against `^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$` (else close `4008`), stores it as `client_name`, and assigns `worker-<12 hex>` as the authoritative registry id (CR-026)
4. Coordinator assigns candidate training tasks
5. Worker returns `task_result` envelopes plus binary numpy frames; the typed parse requires `task_id` / `candidate_id` / `correlation` ∈ [0, 1] / `success` / `epochs_completed`, and rejects JSON `true`/`false` for the int/float fields (`isinstance(True, int)` is true in Python)
6. Heartbeat keepalive (default 30s timeout)
7. Auto-deregistration on heartbeat timeout
8. Task reassignment on worker failure (default 120s timeout)
9. Session teardown calls `coordinator.handle_worker_disconnect(worker_id)` -- which requeues any in-flight task, then deregisters the worker and drops its send callback -- and clears `AnomalyDetector` history for that `worker_id` (`clear_worker`) so reconnect churn cannot grow `_worker_history` without bound or let a recycled id inherit stale anomaly signals

**Result ownership & tensor validation** (`WorkerCoordinator.submit_result` / `WorkerProtocol.validate_tensors`):

- Only the worker recorded in `PendingTask.assigned_worker_id` may complete a task. A peer / stale / wrong `worker_id` is rejected (`False`); the task stays incomplete under the original assignee, and nothing is freed: the submitting worker's registry slot keeps whatever task it holds now (juniper-cascor#793; a late valid result for a task the sweep took back arrives while its sender computes its next task).
- A result for a task whose `assigned_worker_id` is `None` (the pre-dispatch / post-requeue window) is rejected **without** freeing the submitter's busy slot, so an unrelated active assignment is not wiped.
- `validate_tensors` returns validation errors (does not raise) for non-dict manifest entries, missing `shape` / `dtype`, empty `weights` (`Tensor weights: empty array` instead of a zero-size `np.max`), shape/dtype mismatches, and NaN/Inf / magnitude violations -- keeping the WebSocket result path from crashing the coordinator session.
- A `success=True` result with a missing or empty `weights` tensor is rejected, checked **before** `validate_tensors` so an empty / absent `tensor_manifest` cannot skip the guard. Otherwise `_dispatch_to_remote_workers` rebuilds a `CandidateUnit` at random-init parameters that still carries the worker's claimed correlation, poisoning N-best selection. `success=False` may legitimately omit weights. This guard frees the worker and requeues the task, like the schema and tensor rejects.
- **A rejected result is requeued once per task per round** (juniper-cascor#792). The schema, weightless-success and tensor rejects are deterministic, and the requeued task carries the same seed and tensors, so `_reject_and_requeue_task` frees and requeues only while `PendingTask.fast_reclaims` is below `_MAX_FAST_RECLAIMS` (1), the counter R53-F1's `release_refused_result` also spends. A further reject leaves the task with its worker until the 120s sweep, a new round or `cancel_round`. Log line: `Task <id> rejected again from worker <w> — it stays assigned until the reassignment sweep`.

**In-flight task recovery** -- four distinct immediate-requeue paths on `WorkerCoordinator`, each with its own trigger and log line (do not assume any failure waits 120s), and a fifth that is keyed and capped (`release_refused_result`, under the receive-site guards below):

| Trigger | Method | Worker released via | Log line |
|---------|--------|---------------------|----------|
| Schema / tensor-manifest reject inside `submit_result` | `_reject_and_requeue_task` | `complete_task(..., success=False)` | `Task <id> requeued after rejected result from worker <w>` |
| Soft `task_result` binary-frame abort (text instead of bytes, frame over 100 MB, `BinaryFrame.decode` `ValueError`) | `abort_in_flight_result` | `complete_task(..., success=False)` | `Task <id> requeued after soft result-frame abort from worker <w>` |
| Clean WebSocket close, including mid-binary-frame | `handle_worker_disconnect` | `registry.deregister` + `unregister_send_callback` | `Task <id> requeued after worker <w> disconnect` |
| `task_assign` never delivered (`send_json` / `send_bytes` raised after `get_next_assignment`) | `requeue_after_dispatch_failure` | `complete_task(..., success=False)` | `Task <id> requeued after dispatch send failure to worker <w>` |

- All four clear `assigned_worker_id`, refresh `dispatched_at`, and append to `_unassigned_tasks`; each is a no-op if the task is already completed or already queued.
- `handle_worker_disconnect` is called from the worker-stream session `finally` and holds `self._lock` across the requeue **and** the deregister (CONC-10 lock discipline), so a concurrent `get_next_assignment` cannot land a task on a worker about to disappear.
- `_try_dispatch_task` wraps `send_json` **and** the `send_bytes` frame loop in one `try`, so a partial-send failure is caught too; it logs `Dispatch send failed for task <id> to worker <w> — requeueing` before the rollback. The per-connection `_make_send_callback` only returns `False` on failure and performs no coordinator rollback.
- Receive-site guards reject non-object JSON and a malformed / over-32-entry `tensor_manifest` before binary receive, with an in-band error. Non-object JSON and a `tensor_manifest` that is not an object do **not** requeue (unlike the per-frame guards, which route through `_abort_soft_result_frame`), so recovery there still falls back to disconnect or the 120s timeout.
- **A refused result that names the held task frees its worker once per task per round** (R53-F1, the Overtoad's rulings S23-Q1 and S24-Q1, as in juniper-service-core's pool). An over-32-entry `tensor_manifest` calls `release_refused_result(worker_id, task_id)` with the id the result names. When the coordinator has that task assigned to the worker, the worker's registry slot holds that task or nothing, and the task was not freed this way before in the round (`PendingTask.fast_reclaims` below `_MAX_FAST_RECLAIMS`, 1), the task goes to the tail of `_unassigned_tasks` and the worker is freed (`complete_task(..., success=False)`), so the dispatch after the result hands it the next task, or the same one when no other is queued. The slot can be empty while the assignment stands: a soft abort naming an unknown id frees the slot without requeueing, and a disconnect can then drop the worker's entry; freeing there takes nothing back. Log line: `Task <id> requeued after a refused result from worker <w>`. Frames the worker still sends after the refusal are logged as strays and ignored.
- Nothing is released, and a worker that holds a task keeps it until the 120s sweep, a new round or `cancel_round`, when such a result names no task (no `task_id`, or `null`), an id of no task, or a task the coordinator has assigned to another worker or to none (a late copy of a dropped task, another worker's task, a finished one); when the worker's registry slot holds a different task (freeing would clear that task's slot); and at a second refusal of the same task in a round. A worker whose slot still names a task that a soft abort took from it and the coordinator has since given another worker is freed by none of those three, as before; its disconnect frees it. A result with no `task_id` that reaches `submit_result` is rejected as an unknown id and frees nothing either (ruling S24-Q1).
- Heartbeat / stale-worker reaping (`_check_stale_workers`) fires after `JUNIPER_CASCOR_REMOTE_WORKERS_HEARTBEAT_TIMEOUT` (default 30s); the orphaned-assignment fallback (`_check_task_timeouts`) after `JUNIPER_CASCOR_REMOTE_WORKERS_TASK_REASSIGNMENT_TIMEOUT` (default 120s). The fallback requeues the timed-out task (once: it never queues a task twice) and frees its worker only while the worker's registry slot still holds that task, as juniper-service-core's pool does; a worker that has since been handed another task keeps it.
- **Round cancellation** -- `cancel_round` captures every worker still holding an in-flight assignment **before** clearing the coordinator maps, then calls `registry.complete_task(worker_id, success=False)` for each. Without that release the worker stays busy forever: `assign_task` keeps returning `False`, `get_next_assignment` refuses it work, and `_check_task_timeouts` cannot help because pending tracking is already gone.
- Details: [`docs/api/JUNIPER_CASCOR_API_REFERENCE.md`](../docs/api/JUNIPER_CASCOR_API_REFERENCE.md) § WS `/ws/v1/workers`.

**The shared pool** (`JUNIPER_CASCOR_REMOTE_WORKERS_POOL=shared`, the default since stage 4; everything above is `own`, cascor's pool). Stages 3 and 4 of juniper-ml's `notes/JUNIPER_2026-12-19_JUNIPER-ECOSYSTEM_CASCOR-WORKER-POOL-MIGRATION-PLAN.md`: `/ws/v1/workers` is served by juniper-service-core's registry, coordinator and stream (`juniper-service-core>=0.8.1`; 0.8.0 logs every worker disconnect as an ERROR) through `api.workers.shared_pool`. Setting `JUNIPER_CASCOR_REMOTE_WORKERS_POOL=own` is the rollback; no release is needed. Stage 5 deletes `own`.

- The wire does not change. `CascorWorkerTaskProtocol` builds the same `task_assign` envelope and frames and runs the same result checks (schema, frame decode, weightless success, `validate_tensors`), so any juniper-cascor-worker that works against `own` works against `shared`.
- The cascade's calls do not change: `SharedPoolCoordinator.submit_tasks(round_id, tasks, tensors)` and `collect_results(timeout)` keep cascor's shape, and each `TaskResult.round_id` is the round of the task the coordinator dispatched.
- Kept from cascor: the global admission cap (`WorkerAdmission` over `WebSocketManager.try_admit`), the `"workers"` bucket and channel, the rate limiter, audit logger and worker metrics, the `/v1/workers` routes and the Prometheus bridge.
- What differs, each by the plan's rulings: a frame that does not decode, and a `tensor_manifest` that is not an object, are rejected results (`result_ack` `rejected`), requeued once per task per round like every reject (rows 1 and 13); a text frame where a tensor frame belongs, or a frame over 100 MB, is released keyed and capped like the over-32 refusal, so an id-less or late one frees nothing (row 4); one result's frames may not sum past `JUNIPER_CASCOR_REMOTE_WORKERS_MAX_TOTAL_BINARY_SIZE` (100 MiB; row 12); a disconnect requeues every task the coordinator assigned to the worker (row 8); the anomaly detector is service-core's (`score` for `correlation`, row 16); refusal texts differ (row 21).
- `src/tests/unit/api/test_worker_pool_switch.py` drives `/ws/v1/workers` through `create_app` under both values, with the ruled differences asserted per pool.

---

---

## Core Components Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

### CascadeCorrelationNetwork

Main neural network class (`src/cascade_correlation/cascade_correlation.py`).

**Key Methods**:

- `fit()` -- Train the network (full cascade correlation loop)
- `forward()` -- Forward pass through the network
- `train_output_layer()` -- Output layer weight training
- `train_candidates()` -- Candidate unit training (parallel)
- `get_accuracy()` -- Classification accuracy
- `save_to_hdf5()` / `load_from_hdf5()` -- HDF5 serialization
- `create_snapshot()` -- Network state snapshot

**Training Process**:

1. Train output layer on current network (quickprop/backprop)
2. Generate candidate pool (configurable size, default 8)
3. Train candidates in parallel on residual error (decorrelated)
4. Select best candidate (highest correlation, threshold: 0.4)
5. Freeze candidate weights, add to network
6. Repeat until convergence or max hidden units reached

### CandidateUnit

Single candidate hidden neuron (`src/candidate_unit/candidate_unit.py`).

- Configurable activation (tanh, sigmoid, relu)
- Decorrelated training: maximizes correlation with output residuals
- Early stopping with patience parameter
- Picklable via `ActivationWithDerivative` wrapper (solves multiprocessing serialization)

### SpiralProblem

Two-spiral classification problem (`src/spiral_problem/`).

- `SpiralProblem` -- Orchestration and training workflow
- `DataProvider` -- Spiral data generation
- Configurable: number of spirals, rotations, noise

### Configuration

Network configuration via `CascadeCorrelationConfig` dataclass:

```python
from cascade_correlation.cascade_correlation import CascadeCorrelationNetwork
from cascade_correlation.cascade_correlation_config.cascade_correlation_config import CascadeCorrelationConfig

config = CascadeCorrelationConfig(input_size=2, output_size=2)
network = CascadeCorrelationNetwork(config=config)
network.fit(x_train, y_train, epochs=100)
accuracy = network.get_accuracy(x_test, y_test)
```

Application/API configuration via Pydantic Settings:

- Class: `api.settings.Settings` (inherits `pydantic_settings.BaseSettings`)
- Prefix: `JUNIPER_CASCOR_`
- Loads from environment variables, `.env` file, or Docker secrets
- Cached via `get_settings()`

### Custom Exceptions

Defined in `cascade_correlation_exceptions/`:

- `ConfigurationError` -- Invalid configuration
- `TrainingError` -- Training failures
- `ValidationError` -- Input validation failures

---

---

## Constants Configuration Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

Hierarchical structure in `src/cascor_constants/`:

| Module | Purpose |
|--------|---------|
| `constants.py` | Master constants file |
| `constants_model/` | Network architecture defaults (input_size, output_size, max_hidden_units) |
| `constants_candidates/` | Candidate training parameters (learning_rate, epochs, pool_size, patience) |
| `constants_activation/` | Activation functions and their derivatives |
| `constants_logging/` | Logging formatters, handlers, levels |
| `constants_problem/` | Problem-specific settings (spiral parameters) |
| `constants_hdf5/` | Serialization paths and keys |
| `constants_api/` | API-layer defaults — `constants_api_defaults.py` exposes 49 constants prefixed `_PROJECT_API_*` covering Pydantic field defaults for `NetworkCreateRequest` / `TrainingStartRequest`, lifecycle defaults, middleware body/rate-limit defaults, observability defaults, TLS minimum versions, decision-boundary resolution bounds, juniper-data integration timeouts, and inter-service URL templates |

### Cross-repo alignment (Wave 5 verified)

| Source of truth | Alignment requirement |
|-----------------|-----------------------|
| `cascor_constants/constants_api/constants_api_defaults.py` | `_PROJECT_API_NETWORK_*_DEFAULT` values must equal the corresponding `Field(default=...)` in `src/api/models/network.py` and `src/api/models/training.py` |
| `src/api/workers/protocol.py` `MessageType(StrEnum)` | Canonical wire-protocol message types — `juniper-cascor-worker/constants.py` and `juniper-cascor-client/constants.py` mirror these strings bit-identically |
| `src/api/security.py` `APIKeyHeader(name="X-API-Key")` | The literal `"X-API-Key"` is the canonical header name; all clients must use the same string |
| `src/api/workers/protocol.py` `BinaryFrame.encode/decode` | Header struct format `<I` and dtype encoding `utf-8` define the binary frame layout — workers must use the same struct format and encoding |

---

---

## Documentation Files Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

### User Documentation (`docs/`)

| Directory | Contents |
|-----------|----------|
| `docs/` (root) | INDEX.md, DOCUMENTATION_OVERVIEW.md, DEVELOPER_CHEATSHEET.md, USER_MANUAL.md, ENVIRONMENT_SETUP.md |
| `docs/api/` | API_REFERENCE.md, API_SCHEMAS.md |
| `docs/ci_cd/` | QUICK_START.md, ENVIRONMENT_SETUP.md, MANUAL.md, REFERENCE.md, BRANCH_PROTECTION.md |
| `docs/install/` | QUICK_START.md, ENVIRONMENT_SETUP.md, USER_MANUAL.md, REFERENCE.md |
| `docs/overview/` | CONSTANTS_GUIDE.md |
| `docs/source/` | QUICK_START.md, ENVIRONMENT_SETUP.md, MANUAL.md, REFERENCE.md |
| `docs/testing/` | QUICK_START.md, ENVIRONMENT_SETUP.md, MANUAL.md, REFERENCE.md, SELECTIVE_TESTING_GUIDE.md |

### Development Documentation (`notes/`)

| File | Description |
|------|-------------|
| `notes/ARCHITECTURE_GUIDE.md` | System architecture overview |
| `notes/FEATURES_GUIDE.md` | Feature documentation and usage |
| `notes/API_REFERENCE.md` | API reference (development version) |
| `notes/PRE-DEPLOYMENT_ROADMAP-2.md` | Pre-deployment roadmap (consolidated) |
| `notes/JUNIPER-CASCOR_POST-RELEASE_DEVELOPMENT-ROADMAP.md` | Post-release development roadmap |
| `notes/INTEGRATION_ROADMAP-01.md` | Cascor-Canopy integration tracker |
| `notes/PHASE2_SERVICE_API_PLAN.md` | Phase 2 service API plan |
| `notes/PERFORMANCE_TESTING_PLAN.md` | Performance testing plan |
| `notes/DEPENDENCY_UPDATE_WORKFLOW.md` | Dependency management workflow |
| `notes/CI_PIPELINE_DEVELOPMENT_PLAN.md` | CI/CD pipeline plan |
| `notes/setup_config_guides/` | Setup guides (Serena, Exa, forkserver, CI/CD) |
| `notes/templates/` | Templates (roadmap, issue, PR, release notes) |
| `notes/history/` | Archived development notes (50+ files) |

---

---

## Key Dependencies Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

### Core (always installed)

| Package | Purpose |
|---------|---------|
| `numpy>=1.24.0` | Numerical computations |
| `pydantic>=2.0.0` | Data validation and settings |
| `sentry-sdk>=2.0.0` | Error tracking |
| `python-dotenv>=1.0.0` | Environment file loading |

### ML Extra (`pip install juniper-cascor[ml]`)

| Package | Purpose |
|---------|---------|
| `torch>=2.0.0` | Neural network tensors and operations |
| `h5py>=3.0.0` | HDF5 file serialization |
| `matplotlib>=3.5.0` | Plotting and visualization |
| `PyYAML>=6.0` | YAML configuration parsing |

### API Extra (`pip install juniper-cascor[api]`)

| Package | Purpose |
|---------|---------|
| `fastapi>=0.100.0` | REST API framework |
| `uvicorn[standard]>=0.20.0` | ASGI server |
| `pydantic-settings>=2.0.0` | Environment-based configuration |

### Observability Extra (`pip install juniper-cascor[observability]`)

| Package | Purpose |
|---------|---------|
| `prometheus-client>=0.20.0` | Prometheus metrics |

### Test Extra (`pip install juniper-cascor[test]`)

| Package | Purpose |
|---------|---------|
| `pytest>=6.0` | Test framework |
| `pytest-asyncio>=0.21.0` | Async test support |
| `pytest-cov` | Coverage reporting |
| `pytest-timeout` | Test timeout enforcement |
| `pytest-xdist` | Parallel test execution |
| `coverage[toml]` | Coverage with TOML configuration support |
| `httpx>=0.24.0` | Async HTTP client (API testing) |
| `responses>=0.23.0` | HTTP mocking |
| `dill>=0.3.6` | Extended pickling |
| `psutil>=5.9.0` | System metrics for benchmarks |
| `juniper-ci-tools>=0.10.1,<0.12.0` | The engine of `util/run_tests.py` (see [Running Tests Locally](#running-tests-locally)) |

### All Extras (`pip install juniper-cascor[all]`)

Installs: `ml`, `api`, `observability`, `test`, `juniper-data`

---

---

## Running Tests Locally

Written for `util/run_tests.py` (2026-11-30); not relocated from `AGENTS.md`.

`util/run_tests.py` runs any subset of this repo's tests with the commands CI runs. It reads them from the workflows on every run, so it cannot drift from CI. It installs nothing, torch included: install the `[all]` extra (`pip install -e ".[all]"`) into the environment you run it with, as CI's jobs that run `src/tests` do. Its `[test]` part carries `juniper-ci-tools>=0.10.1,<0.12.0`, the runner's engine; without it, or with an engine outside that range, the script prints the `pip install` that adds it and exits `3`.

```bash
python3 util/run_tests.py                       # what a pull request gates on: the seven lanes of `all`
python3 util/run_tests.py unit                  # the unit tests, then the coverage floor
python3 util/run_tests.py accuracy -- -x -vv    # src/tests/unit/test_accuracy.py alone (floor off); after -- goes to pytest
python3 util/run_tests.py golden-regression -k trajectory    # one golden test: by its lane and -k, not by its file
python3 util/run_tests.py --timeout 0 long-running-tests performance-smoke    # two nightly lanes, without the 15-minute step limit
python3 util/run_tests.py --changed             # the lanes and test files the branch touches (vs origin/main)
python3 util/run_tests.py --failed              # the failures of the last run, again
python3 util/run_tests.py --help                # every selector, option and exit code
```

**Lanes.** Each lane is a workflow job that runs pytest, named by its job id. The two package workflows' jobs are both named `test`, so their lanes are named by the workflow, and form the `packages` group.

| Selector | What it runs |
|---|---|
| `unit-tests` (`unit`) | `ci.yml`'s unit tests: `-m "unit and not slow"` on `src/tests/unit` with coverage, then `coverage report --fail-under=${COVERAGE_FAIL_UNDER}` (80, from the workflow's `env:`). `src/tests/unit` names it too |
| `quick-integration-tests` (`quick-integration`) | `ci.yml`'s `--integration -m "integration and not slow"` run on `src/tests/integration`, with `--timeout=60 --maxfail=2`. `src/tests/integration` names it too |
| `integration-tests` (`integration`) | `ci.yml`'s `Full Integration Tests`: the same tests, with `--timeout=120 --maxfail=3` |
| `conformance` | `conformance.yml`'s WS-6 gate: `-m conformance --conformance --slow --integration` on `src/tests/conformance`, serial, with the workflow's `env:` (`OMP_NUM_THREADS=1` and the other single-thread variables, `CASCOR_NUM_PROCESSES=1`, `JUNIPER_CASCOR_LOG_LEVEL=ERROR`). `src/tests/conformance` names it too |
| `golden-regression` | `golden-regression.yml`'s WS-6 gate: `-m golden --golden --slow --integration` on `src/tests/integration`, serial, with the same variables. Its float goldens are calibrated on the Python and torch its `env:` names (3.13 and 2.11.0): the preflight checks the torch pin, and the interpreter is the one `--python` names |
| `cascor-model` | `ci-cascor-model.yml`'s `test` job: the package's tests in `juniper-cascor-model/` with coverage, then its per-file gate (`juniper-coverage-gap-map --enforce`). It also needs the package's `[full]` extra (`columnar`), which the preflight names when it is missing. `juniper-cascor-model` names it too |
| `protocol` | `ci-protocol.yml`'s `test` job: the package's tests in `juniper-cascor-protocol/` with `--cov-fail-under=95`, then its per-file gate. `juniper-cascor-protocol` names it too |
| `security` | optional: the `Security Scans` job's test step, `src/tests/unit/test_gitleaks_pr_scan.py --noconftest` with `GITLEAKS_PARITY_REQUIRED=1`, which makes its skip a failure. Needs the gitleaks binary on `PATH`, or named by `GITLEAKS_BIN`. The job's Gitleaks scan, Bandit and pip-audit are left out: they run no test |
| `slow-unit-tests` (`slow-unit`), `slow-integration-tests` (`slow-integration`) | optional: `scheduled-tests.yml`'s nightly `-m "unit and slow"` and `-m "integration and slow"` runs. That workflow runs on a schedule or by hand, never on a pull request |
| `long-running-tests` (`long-running`), `performance-smoke` | optional: the same workflow's `-m long` run over `src/tests` and its untimed `src/tests/performance` smoke. Give them `--timeout 0`: CI allows `long-running-tests` GitHub's 6-hour job limit (each test 600 seconds) and `performance-smoke`'s step 30 minutes (its `timeout-minutes`), while the runner stops every step at 15 minutes, as juniper-ci-tools 0.10.x reads no `timeout-minutes`. In CI each took under 20 seconds on 2026-11-30 |
| `all` (the default) | `unit-tests`, `quick-integration-tests`, `integration-tests`, `conformance`, `golden-regression`, `cascor-model` and `protocol`: every lane a pull request gates on |
| `packages` | `cascor-model` and `protocol` |
| `optional` | `security` and the four nightly lanes; each runs only when named |
| `unittest` | every suite a workflow runs with `python3 -m unittest`: none today, as every test here is pytest's |

A test file under a gating lane's directory can be named by path, file name or stem (`src/tests/unit/test_accuracy.py`, `test_accuracy.py`, `test_accuracy`, `accuracy`), by a glob (`'*snapshot*'`), or narrowed to a class or test (`src/tests/unit/test_accuracy.py::TestAccuracyShapes`, or `src.tests.unit.test_accuracy.TestAccuracyShapes`). The first lane whose directory holds it then runs it alone, with the coverage gates off. Four lanes run `src/tests/integration`, and the first is `quick-integration-tests`, whose `-m "integration and not slow"` deselects the golden tests (they are marked `slow`): name a golden test by its lane and `-k` (`golden-regression -k trajectory`), not by its file. A test under `src/tests/performance` is named the same way (`performance-smoke -k baseline`), since no gating lane's directory holds it. `tests` is no selector: the repository root's `tests` is a link to `util/run_all_tests.bash`.

**Where a local run differs from CI.**

- `JUNIPER_CASCOR_LOG_DIR` is removed before the engine starts. CI never sets it, but juniper-ml's experiment stacks set it for the service, and six unit tests assert its unset fallback (`src/tests/unit/api/test_q6_log_dir_override.py`'s `TestServiceTierOverride` and `src/tests/unit/api/test_service_launcher.py`'s `TestResolveLogDir`): with it set they fail locally and pass in CI. The engine's `RepoSpec.unset_env`, planned for juniper-ci-tools 0.11.0, will take this over from the script.
- Nothing is installed. CI's unit and integration jobs install the newest CPU torch first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`; the macOS leg takes PyPI's), and the two WS-6 gates pin theirs, so the preflight warns when the environment holds another torch.
- One interpreter runs every lane: CI's unit tests run on Python 3.12, 3.13 and 3.14 (and 3.12 on macOS), the WS-6 gates on 3.13, `cascor-model` on 3.12, `protocol` on 3.12 and 3.13, and the rest on 3.14.
- Three nightly lanes' `Check the lane executed its tests` step (`util/check_junit_executed.py`) is left out: it reads the JUnit report at CI's path, and the runner moves reports to the run directory. So a nightly lane whose every test is skipped passes here and fails in CI. The engine's planned 0.11.0 report map (G7) will keep the step.

**How a lane is read.** A job's steps that run pytest, `coverage report` or a command given `--coverage-json` are its commands. `--list` names every other step as left out, and a left-out step that runs a test is refused instead, so no test is dropped unseen. The runner expands `${{ env.NAME }}`, `$NAME` and `${NAME}` from the workflow's, the job's and the step's `env:` blocks, and runs each step with those variables set. A command it still cannot run without a shell is a usage error that names the step: teach the runner that shape in the same change.

**How it runs.** Every selected job runs (CI stops at the first failure), each step in its own process group with stdin from /dev/null, `-j auto` jobs at a time. A job that fails alongside others is re-run alone, and passes as `RERUN-PASS` if it then passes. Each child gets `PYTHONPATH` set to this checkout (or a package lane's directory), so a lane tests this checkout's code: the preflight refuses a lane whose package would import from somewhere else, and names any missing requirement with the `pip install` that adds it. `TMPDIR` is never the system temp directory, `DISPLAY` and `WAYLAND_DISPLAY` are removed, and the D-Bus session address points nowhere. The coverage data, every `--cov-report` file and the `--junitxml` report go to the run directory, never into the checkout, where CI writes them (`reports/`, and each package's `coverage.json`).

| Option | Effect |
|---|---|
| `-k EXPR` | only tests whose name matches (pytest `-k` / unittest `-k`; repeatable). Turns the coverage gates off |
| `--changed`, `--base REF` | add what the branch touches, against the merge base with `--base` (default `origin/main`): each gating lane whose workflow, installed package, `pyproject.toml` or test directory a changed file is in, else the test files that name a changed file |
| `--failed`, `--lf` | add the jobs that failed or timed out in the last recorded run of this checkout |
| `-l`, `--list` | list what the selectors select, the steps left out and why a lane is optional, and exit |
| `-j N`, `--jobs N` | jobs at once (`auto`: half the CPUs, at most 8). `-j 1` runs them in order |
| `-x`, `--fail-fast` | start nothing new after the first failure |
| `--timeout SECONDS` | per step (default 900; `0`: none); the step's process group is killed when it expires |
| `--no-rerun` | do not re-run a failed job alone |
| `--no-coverage` | run pytest without coverage and skip the coverage gates |
| `--python PATH` | the interpreter for every command (default: the one running the script), for example `"$VIRTUAL_ENV/bin/python"` |
| `-n`, `--dry-run` | print the environment, the preflight and every command; run and write nothing |
| `--clean-env` | also remove `CLAUDE*`, `JUNIPER_*` and `WTC_*` variables from the children, as on a CI runner |
| `--tmpdir DIR` | the children's `TMPDIR` (default: the inherited one, else the primary checkout's `tmp/`) |
| `-s`, `--stream` | show each step's output live (the default when one job is selected) |
| `-q`, `--quiet` | print only failures and the summary |
| `--tail N` | lines of a failing step's output to print (default 30) |
| `--color WHEN` | `auto`, `always` or `never` |
| `--log-dir DIR` | where run directories go |
| `--checkout DIR` | the checkout to test (default: the one holding the script) |

Arguments after `--` go to the runner of the selected jobs (`-- -x -vv` for pytest).

**Records.** Each run writes one log per step, `summary.json` (schema 1) and `summary.txt` under the primary checkout's `tmp/run-tests/<checkout name>/<UTC stamp>/`, with a `latest` link, and each lane's coverage data, coverage reports and JUnit XML beside its logs. Nothing is pruned.

**Exit codes.** `0` passed; `1` a job failed or timed out; `2` a usage error, or a workflow the runner cannot read; `3` nothing failed, but a lane could not run (UNAVAILABLE), or the engine is missing or outside the script's range; `5` no test ran (`-k`, or the test a selector named, matched nothing); `130` interrupted.

`util/run_tests.py` is a thin spec over the shared engine, `juniper_ci_tools.run_tests` (juniper-ci-tools 0.10.1, whose canonical home is juniper-ml's `juniper-ci-tools/` tree). The spec declares this repo's lane strategies (the two workflow lists), the `OPT_IN` table, the variables it removes and the `--help` text as a `RepoSpec`; everything that runs is the engine's. `src/tests/unit/test_run_tests.py` pins the spec against the real workflows and this section, through the engine's public API only, and the `unit-tests` job collects it. The engine's own suite is juniper-ml's `juniper-ci-tools/tests/test_run_tests.py`.

That file loads the runner, so a `pytest` run that collects `src/tests/unit` needs the engine too. Without it, the file is one collection error that names the install, and the rest of the run goes on. The `[test]` extra and `dependency-docs`' later `juniper-ci-tools` install (that job installs `.[all]` first) ask for the same range, the script's `ENGINE_REQUIREMENT`, so no later step replaces the engine a job's tests ran with. The jobs that install `juniper-ci-tools` alone, for its lints and screens (`ci.yml`'s `docs`, `sequence-safety.yml` and `main-verify.yml`), keep `>=0.9.0,<0.10.0`, and so do the package workflows' per-file gates: those jobs install their own package's extras, which carry no engine, and the runner never offers their install, which would remove it. `util/run_coverage.bash` (`make coverage`) still reproduces the coverage floor on its own.

---

---

## Further Reading

- [`AGENTS.md`](../AGENTS.md) — the resident agent guide this material was relocated from.
- [`docs/INDEX.md`](INDEX.md) — index of this repository's documentation.
- [`docs/DEVELOPER_CHEATSHEET.md`](DEVELOPER_CHEATSHEET.md) — quick-reference card for development.
