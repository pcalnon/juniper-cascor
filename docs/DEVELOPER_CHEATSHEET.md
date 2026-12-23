# Developer Cheatsheet — juniper-cascor

**Version**: 1.0.15  |  **Date**: 2026-12-14  |  **Project**: juniper-cascor

---

## Common Commands

**The following commands launch a full set of Juniper Project services: start services in the order listed below:**

- juniper-data: cd /home/pcalnon/Development/python/Juniper/juniper-data && conda activate JuniperData && pip install -e ".[all]" && PYTHON_GIL=0 uvicorn juniper_data.api.app:app --host 0.0.0.0 --port 8100
- juniper-cascor: cd /home/pcalnon/Development/python/Juniper/juniper-cascor/src && conda activate JuniperCascor1 && JUNIPER_CASCOR_PORT=8201 python server.py
- Public/container bind only when fronted: if `JUNIPER_CASCOR_HOST` is non-loopback (for example `0.0.0.0`), also set a bind attestation — `JUNIPER_CASCOR_LOOPBACK_PUBLISH_ATTESTED=true` after verifying a loopback-only host-publish, or `JUNIPER_CASCOR_AUTH_PROXY_ATTESTED=true` after verifying a fronting authenticating reverse proxy fronts the port.
- juniper-canopy: cd /home/pcalnon/Development/python/Juniper/juniper-canopy/src && conda activate JuniperCanopy1 && CASCOR_SERVICE_URL="<http://localhost:8201>" uvicorn main:app --host 0.0.0.0 --port 8050

> **Conda env naming:** the live envs are **versioned** — `JuniperCascor1`, `JuniperCanopy1` (the bare `JuniperCascor` / `JuniperCanopy` are now `*-DEPRECATED` with a broken toolchain; `JuniperData` is unversioned). Discover yours with `conda env list | grep Juniper<App>` and use that name; rebuilds increment the suffix.

**General list of useful Commands:**

| Task                                    | Command                                                                                                     |
|-----------------------------------------|-------------------------------------------------------------------------------------------------------------|
| Run application, training only          | `cd src && python main.py`                                                                                  |
| Run API server and cascor training loop | cd src && JUNIPER_CASCOR_PORT=8201 uvicorn api.app:app                                                      |
|                                         | cd src && JUNIPER_CASCOR_PORT=8201 python server.py                                                         |
|                                         | Note: server.py — starts uvicorn on settings.host:settings.port (default 127.0.0.1:8200)                    |
| Run all tests                           | `cd src/tests && bash scripts/run_tests.bash`                                                               |
| Unit / integration tests                | `bash scripts/run_tests.bash -u` / `bash scripts/run_tests.bash -i`                                         |
| Tests with coverage                     | `bash scripts/run_tests.bash -v -c`                                                                         |
| Run by marker                           | `python -m pytest -m "spiral" -v`                                                                           |
| Long-running tests                      | `python -m pytest --run-long`                                                                               |
| Benchmarks (quiet)                      | `cd src/tests/scripts && bash run_benchmarks.bash -q -n 10`                                                 |
| Pre-commit                              | `pre-commit run --all-files`                                                                                |
| Type check                              | `cd src && python -m mypy cascade_correlation/ candidate_unit/ --ignore-missing-imports`                    |
| Lint / format / isort                   | `python -m flake8 . --max-line-length=512` / `python -m black --check .` / `python -m isort --check-only .` |
| Security scan                           | `bandit -r src/`                                                                                            |

> See: [AGENTS.md](../AGENTS.md) | [Configuration Reference](install/REFERENCE.md)

---

## Service Operations

```bash
conda activate JuniperCascor1 && cd juniper-cascor && pip install -e ".[all]"
cd src && python main.py                                       # native start
curl -s http://localhost:8200/v1/health | python -m json.tool  # health
docker compose --profile full up -d                            # Docker start
```

> See: [Ecosystem Service Ports](https://github.com/pcalnon/juniper-ml/blob/main/docs/REFERENCE.md#service-ports) | [juniper-deploy AGENTS.md](https://github.com/pcalnon/juniper-deploy/blob/main/AGENTS.md)

---

## API Endpoints

**Add an endpoint:** Create route under `/v1`, register in `app.py`, add client method in `juniper-cascor-client`.

**WebSocket:** `/ws/training` (metrics), `/ws/control` (commands), `/ws/v1/workers` (remote workers). Over-cap connections close with `1013`; update `ws_client.py`, canopy, and worker clients when adding or changing channels. `/ws/control` non-object JSON keeps the socket open with an `invalid_message` ack (only parse failures close `1003`). Heartbeat/idle timeouts on training/control go through `_numeric_setting` (non-numeric / `MagicMock` stubs fall back). Worker `task_result` acceptance requires ownership (`worker_id == assigned_worker_id`) plus fail-soft tensor-manifest validation — see [API workers socket](api/JUNIPER_CASCOR_API_REFERENCE.md#ws-wsv1workers).

**ASGI transport:** handlers use FastAPI/Starlette only; `websockets` arrives via `uvicorn[standard]` (`requirements.lock` `# via uvicorn`). Major `websockets` bumps (for example 16 → 17) are transport-layer — keep Python ≥ 3.12, sync `conf/requirements-*.txt` with the lock, and smoke `tests/unit/api/test_websocket_*.py` + `test_ws_heartbeat.py` + `tests/integration/api/test_websocket_streaming.py`. Details: [ASGI WebSocket transport](api/JUNIPER_CASCOR_API_REFERENCE.md#asgi-websocket-transport).

### Training Lifecycle Quick Paths

| Endpoint                       | Method | Purpose                                          |
|--------------------------------|--------|--------------------------------------------------|
| `/v1/training/start`           | POST   | Start async training (inline or generated data); `InlineDataset` requires aligned train/val lengths |
| `/v1/training/stop`            | POST   | Request stop (409 while `Investigating` / `Replaying`) |
| `/v1/training/pause`           | POST   | Pause active training                            |
| `/v1/training/resume`          | POST   | Resume paused training                           |
| `/v1/training/reset`           | POST   | Reset lifecycle state and metric buffer          |
| `/v1/training/status`          | GET    | Combined FSM + monitor + training_state snapshot |
| `/v1/metrics`                  | GET    | Latest metric                                    |
| `/v1/metrics/history?count=50` | GET    | Recent metric history                            |

`training_state` now carries phase-granularity fields useful for UI/progress bars:

- `phase_detail` (`training_output`, `training_candidates`, `adding_candidate`, or empty)
- `grow_iteration`, `grow_max`
- `best_correlation`
- `candidates_trained`, `candidates_total`
- `phase_started_at` (ISO timestamp)
- `candidate_epoch`, `candidate_total_epochs` (real-time per-candidate progress)

Metrics nuance:

- `/v1/metrics/history` and `/ws/training` include callback-driven output-phase points (epoch 1, every 25 epochs, final epoch).
- `accuracy` can be `null` for those output-phase callback emissions.
- **C7:** rows always include nullable `f1`/`precision`/`recall`/`roc_auc` (populated on the terminal `training_step` row per drain). `GET /v1/metrics` also returns an `eval_metrics` metadata block. Toggle with `JUNIPER_CASCOR_EVAL_METRICS_ENABLED` (default on; not Prometheus).
- `/ws/training` can also emit `candidate_progress` messages (epoch 1, every 50 epochs, final epoch per candidate).
- Fresh `/ws/training` connects receive `initial_status`, `state`, and `initial_metrics`; resume requests use `{"type":"resume","data":{"last_seq":...,"server_instance_id":...}}` and replay only buffered broadcasts with higher `seq`. Every broadcast is numbered and (unless replay is disabled) buffered, even with no client connected; anything broadcast during the replay follows it before the live stream; a resume that cannot stay gap-free from `resume_ok` on is closed `1011` `Resume replay incomplete`; a `last_seq` that is not a plain integer, or a frame whose `data` is not an object, is answered `malformed_resume`; a `last_seq` above the last `seq` numbered is answered `out_of_range`; a negative one is read as `0`.
- `/ws/control` rate limiting returns an in-band `command_response` with `status:"rate_limited"` and keeps the socket open; it does not close on normal command throttling.
- REST `SecurityMiddleware`: auth before rate limit (a 401 does not burn budget); with auth on, budgets are per API key (`key:…`); with auth off + rate limiting on, per IP (`ip:…`); 429 keeps `Retry-After` / `X-RateLimit-*`; health, docs/OpenAPI/ReDoc, and `/metrics` are exempt.
- `POST /v1/training/start` while the FSM is `Investigating` or `Replaying` returns **409** with the lifecycle reason (not a 500). Exit Investigating via `/v1/snapshots/{id}/retrain` or `/resume`; stop replay via `/v1/snapshots/{id}/replay/control` with `action=stop`.
- Snapshot `restore` / `retrain` / `resume` preflight `Started` / `Paused` / `Replaying` at the route boundary and return **409** (not a misleading 404 from a rejected load).
- C2b progress pairs (`output_epoch`/`output_total_epochs` and `candidate_epoch`/`candidate_total_epochs`) are zeroed at run start and at growth-phase exit, so UI bars never keep the previous pass's terminal values.

**Middleware** (outer→inner when all enabled): RequestId → Prometheus → Security (auth/rate-limit) → SecurityHeaders → RequestBodyLimit → CORS. **Models:** Pydantic (API), dataclasses (config).

**Body limit (CR-024):** mutating HTTP (`POST`/`PUT`/`PATCH`) is capped at 10 MiB (`_PROJECT_API_MAX_REQUEST_BODY_BYTES`). `Content-Length` is early-reject only — the stream-read always enforces the cumulative cap (including under-declared headers). Details: [Request body limits (CR-024)](api/JUNIPER_CASCOR_API_REFERENCE.md#request-body-limits-cr-024).

**Tip — headers / workers / staged moons:**

- `SecurityHeadersMiddleware` always sets nosniff / DENY / referrer / permissions / CSP; HSTS only when `X-Forwarded-Proto: https`.
- Worker `register.worker_id` must match `^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$` or the socket closes `4008`; it is stored as `client_name` only — the server assigns `worker-<12 hex>` as the registry id (CR-026).
- Canopy stages `spirals`/`moons`; `_translate_staged_config` aliases them to juniper-data `spiral`/`moon` at fetch (zero clamps + spiral-field strip).

> See: [API Reference](api/API_REFERENCE.md) | [Cascor API Reference — security headers / workers / staged dialect](api/JUNIPER_CASCOR_API_REFERENCE.md#security-headers-securityheadersmiddleware) | [API Schemas](api/API_SCHEMAS.md)

---

## Configuration

**Add a constant:** Add to the appropriate module in `src/cascor_constants/`, follow `_UPPER_SNAKE` naming, import via `cascor_constants.constants`. Modules: `constants_model/` (architecture), `constants_candidates/` (pool/training), `constants_activation/` (functions), `constants_logging/` (levels), `constants_problem/` (defaults), `constants_hdf5/` (serialization).

> See: [Constants Guide](overview/CONSTANTS_GUIDE.md)

### Environment Variables

| Variable                         | Default                 | Description                            |
|----------------------------------|-------------------------|----------------------------------------|
| `CASCOR_LOG_LEVEL`               | `INFO`                  | Log level override (set before import) |
| `JUNIPER_CASCOR_BLAS_THREADS`    | unset (width `2`)       | Caps `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `OPENBLAS_NUM_THREADS` where still unset, before numpy/torch load, on the CLI and the service. `0` / `off` / `none` opts out. An already-exported variable wins. |
| `JUNIPER_DATA_URL`               | `http://localhost:8100` | JuniperData service URL                |
| `JUNIPER_DATA_API_KEY`           | --                      | API key for JuniperData                |
| `JUNIPER_CASCOR_HOST`            | `127.0.0.1`             | Bind host for the service; non-loopback requires a bind attestation (see the two flags below) |
| `JUNIPER_CASCOR_PORT`            | `8200`                  | Bind port for the service              |
| `JUNIPER_CASCOR_LOOPBACK_PUBLISH_ATTESTED` | `false`       | Bind attestation for non-loopback binds: port reachable only via a loopback-only host publish |
| `JUNIPER_CASCOR_AUTH_PROXY_ATTESTED` | `false`             | Bind attestation for non-loopback binds: a fronting authenticating reverse proxy terminates access |
| `JUNIPER_CASCOR_CORS_ORIGINS`    | `[]`                    | Allowed CORS origins                   |
| `JUNIPER_CASCOR_API_KEYS`        | --                      | API keys for authentication (`[]`/unset = open auth) |
| `JUNIPER_CASCOR_API_KEYS_FILE`   | --                      | Docker-secrets path for keys (`api.secrets.get_secret`); an existing empty/whitespace file returns `""` → open auth with **no** env fallback (compose `_FILE`-only pattern), while an **unreadable** file (`OSError`/`PermissionError`) fails soft to the plain env var |
| `JUNIPER_CASCOR_RATE_LIMIT_ENABLED` | `false`              | Enable REST fixed-window rate limiting in `SecurityMiddleware` |
| `JUNIPER_CASCOR_RATE_LIMIT_REQUESTS_PER_MINUTE` | `60`     | REST window size; per-key when auth is on, per-IP when open |
| `JUNIPER_CASCOR_REQUIRE_AUTH`    | `false`                 | SEC-F01: `true` = refuse boot when keys missing/blank; default WARN-and-run-open |
| `JUNIPER_SKIP_AUTH_POSTURE_CHECK` | unset                 | Escape hatch skipping the boot posture check (`1` to bypass; logged loudly) |
| `JUNIPER_CASCOR_LOG_FORMAT`      | --                      | Set to `json` for JSON logging         |
| `JUNIPER_CASCOR_SENTRY_DSN`      | --                      | Sentry DSN                             |
| `JUNIPER_CASCOR_METRICS_ENABLED` | `false`                 | Enable Prometheus metrics              |
| `JUNIPER_CASCOR_EVAL_METRICS_ENABLED` | `true`             | C7 F1/precision/recall/ROC-AUC on `/v1/metrics`, history, and WS `metrics` (not Prometheus) |
| `JUNIPER_CASCOR_WS_MAX_CONNECTIONS_GLOBAL` | `200`        | Stack-wide WebSocket cap across training, control, and worker sockets |
| `JUNIPER_CASCOR_WS_MAX_CONNECTIONS_PER_IDENTITY` | `5`     | `/ws/control` cap per API-key identity (`ws_identity_key`; blank/whitespace `X-API-Key` → anonymous, global + per-IP caps only) |
| `JUNIPER_CASCOR_WS_MAX_CONNECTIONS_PER_IP` | `5`          | Per-source-IP cap; DoS dampening only and shared behind Docker NAT |
| `JUNIPER_CASCOR_WS_CONTROL_ALLOWED_ORIGINS` | `http://localhost:8050,http://127.0.0.1:8050,https://localhost:8050,https://127.0.0.1:8050` | `/ws/control` Origin allowlist. Accepts JSON-array or comma-CSV. Malformed non-list JSON fails soft to CSV splitting; empty entries are stripped. Empty string disables (opt-out). For docker compose, add `http://juniper-canopy:8050` so canopy's `ControlStreamSupervisor` can connect. |
| `JUNIPER_WS_REPLAY_BUFFER_SIZE` | `1024` | `/ws/training` broadcast replay buffer size. `0` disables resume replay. |
| `JUNIPER_WS_INITIAL_METRICS_COUNT` | `100` | Recent metrics sent as `initial_metrics` on fresh `/ws/training` connect. `0` disables the automatic burst; clients can still send `subscribe_metrics`. |
| `JUNIPER_WS_SEND_TIMEOUT_SECONDS` | `0.5` | Per-client WebSocket send timeout before a slow consumer is dropped from fan-out. |
| `JUNIPER_WS_MAX_MESSAGE_SIZE_BYTES` | `60000` | Serialized JSON threshold for `chunked_message` envelopes. `0` disables chunking (tests only; oversized frames may be dropped by intermediaries). |
| `JUNIPER_WS_CHUNK_PAYLOAD_SIZE_BYTES` | `32000` | Payload slice size for each `chunked_message`. |
| `JUNIPER_CASCOR_WS_MAX_CONNECTIONS` | `50` | Global WebSocket connection cap, including pending `/ws/training` resume handshakes. |
| `JUNIPER_WS_HEARTBEAT_INTERVAL_SEC` | `30` | Training/control heartbeat ping interval (`AliasChoices` name; **not** `JUNIPER_CASCOR_`-prefixed). `<= 0` disables the heartbeat. |
| `JUNIPER_WS_HEARTBEAT_PONG_TIMEOUT_SEC` | `10` | Training/control pong/liveness window before heartbeat close (same `AliasChoices` binding). |
| `JUNIPER_CASCOR_REMOTE_WORKERS_HEARTBEAT_TIMEOUT` | `30.0` | Worker heartbeat stale timeout (CONC-10 reap). |
| `JUNIPER_CASCOR_REMOTE_WORKERS_TASK_REASSIGNMENT_TIMEOUT` | `120.0` | Fallback reassignment for orphaned in-flight tasks. All four immediate-requeue paths (reject, soft abort, clean disconnect, dispatch send failure) bypass this timeout, and so does a task's first refusal in a round for an over-32-entry `tensor_manifest` that names the worker's own task — reaching it means none of them fired. |
| `JUNIPER_CASCOR_REMOTE_WORKERS_POOL` | `shared` | Pool serving `/ws/v1/workers`: `own` (cascor's) or `shared` (juniper-service-core's, behind `api.workers.shared_pool`). `own` is the rollback. |
| `JUNIPER_CASCOR_REMOTE_WORKERS_MAX_TOTAL_BINARY_SIZE` | `104857600` | Most bytes one result's tensor frames may add up to. `shared` pool only. |
| `JUNIPER_CASCOR_AUTO_START_DATA_SERVICE` / `_CANOPY` | `false` | Local companion auto-start; a failed health probe terminates the subprocess and clears `_active_services` (see troubleshooting). |

**Secrets tip:** Prefer a readable non-empty `*_FILE` in compose. If the mount exists but is unreadable, boot continues with the plain env var (or open auth when neither is set) — fix file permissions rather than assuming the env var was ignored.

**BLAS width:** both entry points cap OMP/MKL/OpenBLAS at 2 wherever those three variables are unset (`JUNIPER_CASCOR_BLAS_THREADS`; `0` / `off` / `none` sets nothing). A value exported before start wins, including one variable at a time. Setting them after numpy or torch has loaded does nothing. WS-6 lanes export all three (plus VECLIB and NUMEXPR) as `1`, which beats this default. Detail: [BLAS thread width](install/REFERENCE.md#blas-thread-width).

**Worker tip — the immediate-requeue paths.** Nothing in-flight should wait for the 120s reassignment timeout; grep the coordinator log for the matching line to tell them apart:

| Trigger | Method | Log line |
|---------|--------|----------|
| Schema / tensor reject in `submit_result` | `_reject_and_requeue_task` | `requeued after rejected result` |
| Bad binary frame, socket stays open | `abort_in_flight_result` | `requeued after soft result-frame abort` |
| Clean socket close (incl. mid-frame) | `handle_worker_disconnect` | `requeued after worker … disconnect` |
| `task_assign` send failed post-assignment | `requeue_after_dispatch_failure` | `requeued after dispatch send failure` |
| Over-32-entry `tensor_manifest` naming the worker's own task, its registry slot holding that task or nothing, once per task per round (R53-F1; no id, another id, a slot that holds a different task, or a second refusal waits for the sweep) | `release_refused_result` | `requeued after a refused result` |

The abort and dispatch-failure paths matter most: the worker keeps heartbeating while busy, so CONC-10 never reaps it. See [API Reference — WS `/ws/v1/workers`](api/JUNIPER_CASCOR_API_REFERENCE.md#ws-wsv1workers).

**Worker tip:** A `task_result` with `success=true` and no `weights` tensor is rejected by `submit_result` (checked before `validate_tensors`, so an empty `tensor_manifest` cannot skip it) — otherwise `_dispatch_to_remote_workers` rebuilds a randomly initialized `CandidateUnit` that can win N-best selection. `success=false` may omit weights.

---

## Training Lifecycle and Algorithm Parameters

1. **Output training** -- Train output weights on current architecture
2. **Candidate training** -- Train pool of candidates to maximize correlation with residual error
3. **N-best selection** -- Select candidate with highest |correlation| (above `correlation_threshold`)
4. **Install** -- Freeze candidate, add to network, re-initialize output weights
5. **Repeat** until `target_accuracy` reached or `max_hidden_units` exhausted

```python
config = CascadeCorrelationConfig(
    input_size=2, output_size=2, learning_rate=0.01,
    candidate_pool_size=50, max_hidden_units=50,
    correlation_threshold=0.0005, patience=50, target_accuracy=0.999,
)
network = CascadeCorrelationNetwork(config=config)
```

| Parameter               | Default  | Notes                    |
|-------------------------|----------|--------------------------|
| `learning_rate`         | `0.01`   | Output layer LR          |
| `candidate_pool_size`   | `50`     | Tune to CPU core count   |
| `candidate_epochs`      | `600`    | More = better candidates |
| `correlation_threshold` | `0.0005` | Minimum for selection    |
| `patience`              | `50`     | Early stopping epochs    |
| `max_hidden_units`      | `50`     | Network growth limit     |
| `target_accuracy`       | `0.999`  | Termination goal         |

> See: [API Reference](api/API_REFERENCE.md) | [AGENTS.md](../AGENTS.md#core-components)

---

## HDF5 Checkpoint Format

```python
serializer = CascadeHDF5Serializer()
serializer.save_network(network, "./snapshots/network.h5", include_training_state=True)
loaded = serializer.load_network("./snapshots/network.h5")
```

```bash
python -m snapshots.snapshot_cli verify snapshot.h5            # integrity
python -m snapshots.snapshot_cli list ./snapshots/             # list all
python -m snapshots.snapshot_cli cleanup ./snapshots/ --keep 5 # prune old
```

| HDF5 Group     | Contents                                                 |
|----------------|----------------------------------------------------------|
| `meta`         | UUID, version, timestamps, checksums                     |
| `arch`         | Input/output sizes, hidden units, activation functions   |
| `params`       | Trained weights and biases for all layers                |
| `history`      | Training history, loss, accuracy per epoch               |
| `random_state` | Python, NumPy, PyTorch RNG states (deterministic resume) |

Compression: gzip level 4 (default). Performance: Save <2s, Load <3s, Verify <200ms (100 units).

> See: [Constants Guide -- Serialization](overview/CONSTANTS_GUIDE.md#serialization-constants)

---

## Testing

**Coverage gate:** 80%. Reports: `src/tests/reports/htmlcov/`, `coverage.xml`, `junit.xml`.

| Marker            | Description           | Marker                        | Description                |
|-------------------|-----------------------|-------------------------------|----------------------------|
| `unit`            | Individual components | `spiral`                      | Spiral problem             |
| `integration`     | Full workflows        | `correlation`                 | Correlation calculation    |
| `performance`     | Benchmarking          | `network_growth`              | Growth algorithm           |
| `slow`            | Long-running          | `candidate_training`          | Candidate training         |
| `long`            | Needs `--run-long`    | `validation`                  | Input validation           |
| `gpu`             | Needs GPU/CUDA        | `accuracy` / `early_stopping` | Accuracy / stopping        |
| `multiprocessing` | Multi-process tests   | `requires_juniper_data`       | Needs juniper-data service |
| `golden`          | Needs `--golden`      | `conformance`                 | Needs `--conformance`      |

**WS-6 tip:** Golden and conformance lanes are serial-only (no xdist), pin Python 3.13 + torch 2.11.0 in CI, and require `--golden` / `--conformance` plus `--slow --integration`. Reproduce with `CASCOR_NUM_PROCESSES=1` and single-thread BLAS. Regenerate goldens only with `GOLDEN_CAPTURE=1` after intentional behavior change — see `src/tests/fixtures/golden/README.md` and [CI Quick Start § WS-6](ci_cd/QUICK_START.md#ws-6-gates-golden--conformance).

**API version wiring (BUG-CC-04):** assert `app.version`, `/v1/health` `version`, and `set_build_info` against `api.app._API_VERSION` (`importlib.metadata.version("juniper-cascor")`) — never a pinned `"0.x.y"`. Fixture-only model construction may still use literals. `ResponseEnvelope.meta.version` currently uses `api.models.common._API_VERSION` (literal; may lag).

> See: [Testing Quick Start](testing/QUICK_START.md) | [Testing Reference](testing/REFERENCE.md) | [API version assertions](testing/MANUAL.md#api-version-assertions-bug-cc-04)

---

## Logging and Observability

Levels: TRACE(5) -> VERBOSE(7) -> DEBUG(10) -> INFO(20) -> WARNING(30) -> ERROR(40) -> CRITICAL(50) -> FATAL(60). Set `CASCOR_LOG_LEVEL` before import: `export CASCOR_LOG_LEVEL=DEBUG` or inline `CASCOR_LOG_LEVEL=WARNING python main.py`.

**Prometheus metrics:** Namespace `juniper_cascor_*`. Pattern: `juniper_cascor_<subsystem>_<name>_<unit>`. Grafana: **JuniperCascor** (UID `juniper-cascor`).

> See: [Observability Guide](https://github.com/pcalnon/juniper-deploy/blob/main/docs/OBSERVABILITY_GUIDE.md) | [Configuration Reference](install/REFERENCE.md#logging-configuration)

---

## Dependencies and CI/CD

```bash
# Add dep: edit pyproject.toml, then regenerate BOTH locks (GPU lock, then
# requirements-cpu.lock). Recipe: notes/DEPENDENCY_UPDATE_WORKFLOW.md#regenerating-both-locks
# A lone `--upgrade -o requirements.lock` resolves torch unpinned and leaves the image lock behind.
# Conda env
conda create --name JuniperCascor1 --file conf/conda_environment.yaml
```

Core: `torch`, `numpy`, `h5py`, `matplotlib`, `PyYAML`, `requests`

**Pre-commit hooks:** black, isort, flake8, mypy, bandit, yamllint, shellcheck, markdownlint, pytest-unit (local), coverage-gate (local, 80%), no-unencrypted-env (SOPS guard). **Line length:** 512.

**CI pipeline:** pre-commit -> unit-tests -> integration-tests -> build -> security -> lockfile-check -> required-checks. Separate serial gates: `golden-regression.yml` (OUT-12) and `conformance.yml` (OUT-13). Path-filtered package CI: `ci-protocol.yml`, `ci-cascor-model.yml`.

**Dependabot lockfile:** `lockfile-update.yml` recompiles `requirements.lock` from `pyproject.toml` (fresh output path, torch held at the Dockerfile's `ARG TORCH_VERSION`) and derives `requirements-cpu.lock` in the same signed commit when `CROSS_REPO_DISPATCH_TOKEN` is visible to the run.
That commit can move transitive pins past the conf freeze Dependabot just wrote, and it leaves `ARG TORCH_VERSION` unchanged.
Dependabot uses a separate secret store — missing PAT there is a green no-op; **Lockfile Freshness** still blocks a stale `requirements.lock`.
Register the PAT under Dependabot secrets to restore auto-push.

**CodeQL:** `codeql.yml` runs Python CodeQL (`+security-and-quality`) on push to `main`/`develop`, PRs targeting **`main` only**, and Monday 06:00 UTC.
Required check (`Analyze (python)` in the `main` ruleset); no `workflow_dispatch`.
Dependabot group `codeql-action` bumps `init`/`autobuild`/`analyze` plus `ci.yml` Bandit `upload-sarif` together.
Scheduled `security-scan.yml` is Bandit + `pip-audit --strict` only (no CodeQL, no Gitleaks).

**Claude Code:** `.github/workflows/claude.yml` answers `@claude` on a new issue comment, a new PR review comment, a submitted review, or a newly opened issue (title or body).
It is not a CI check and has no `workflow_dispatch`.
The job `if` is a case-insensitive substring test (`contains()` ignores case, so `@Claude` starts the job too); the action then requires permission `write` or `admin` (a `[bot]` login passes this check without a lookup), a bounded `@claude` (also case-insensitive), and, after a match, a human actor (`allowed_bots` is empty).
For an actor with write access, `@claudette`, `foo@claude`, and an issue **assignment** start a green run that logs `No trigger found, skipping remaining steps`; anyone else's run fails at the write check.
On an open same-repo PR Claude pushes to the PR head. Pushes only go to this repo (`origin`), so a fork PR's head is never updated. Issues and closed or merged PRs get `claude/issue-<number>-<YYYYMMDD-HHmm>` or `claude/pr-<number>-<YYYYMMDD-HHmm>` from the default branch.
Secret: `ANTHROPIC_API_KEY` (model auth). `id-token: write` is used too: the action trades the job's OIDC token for a Claude GitHub App token, which makes the GitHub API calls and pushes (the App must be installed on the repo). The action SHA is outside the `codeql-action` Dependabot group.

**PyPI publish:** cut a GitHub Release (not a bare tag). Tags: `v*` → `publish.yml` (`juniper-cascor`); `juniper-cascor-protocol-v*` / `juniper-cascor-model-v*` → matching sub-package workflows. TestPyPI verify runs in a job of its own, `Verify the TestPyPI install`, which cannot mint a credential and imports from outside any checkout; it uses `--no-deps` and TestPyPI index only, and `Publish to PyPI` needs it. Every publisher builds once: both publish jobs upload the build job's artifact (the dist directory and `SHA256SUMS`), TestPyPI's JSON must list exactly those sha256 after the TestPyPI upload and again before the PyPI one, and PyPI's after; only the uploading jobs hold `id-token: write`. A release that did not reach PyPI: dispatch its workflow from the tag with `-f republish_from_testpypi=true` (copies TestPyPI's files, builds nothing, and refuses unless the tag's newest release run passed its TestPyPI jobs); if that fails, within 30 days use **Re-run failed jobs** (never "Re-run all jobs", nor `gh run rerun` without `--failed`); otherwise cut a new patch version. Keep `pypa/gh-action-pypi-publish` SHA-pinned (Dependabot bumps all three workflows together).

**Twine pins:** `conf/requirements_ci.txt` (and the conda CI freeze) are not the publish uploader. Publish and package-CI jobs `pip install` Twine unpinned for `twine check`; uploads use the action-bundled Twine. Twine 7 rejects Metadata 2.0 and needs `packaging >= 26.1` — smoke `python -m build && twine check dist/*` after a major freeze bump.

> See: [CI Quick Start](ci_cd/QUICK_START.md#dependabot-lockfile-updates) | [CI Quick Start — CodeQL](ci_cd/QUICK_START.md#codeql-and-github-actions-dependabot) | [CI Quick Start — Claude Code](ci_cd/QUICK_START.md#claude-code-workflow) | [CI Manual — Lockfile](ci_cd/MANUAL.md#lockfile-update-workflow) | [CI Manual — CodeQL](ci_cd/MANUAL.md#codeql-analysis) | [CI Manual — Claude Code](ci_cd/MANUAL.md#claude-code-workflow)
> See also: [CI Manual — PyPI Publishing](ci_cd/MANUAL.md#pypi-publishing) | [Twine Pin Surfaces](ci_cd/MANUAL.md#twine-pin-surfaces) | [CI Reference](ci_cd/REFERENCE.md#publish-workflows) | [CI Reference — CodeQL](ci_cd/REFERENCE.md#codeql-analysis) | [CI Reference — Claude Code](ci_cd/REFERENCE.md#claude-code-workflow) | [Dependency Update Workflow](../notes/DEPENDENCY_UPDATE_WORKFLOW.md) | [Environment Setup](install/ENVIRONMENT_SETUP.md)

---

## Troubleshooting

| Symptom                                                               | Cause                                                       | Fix                                                                                                       |
|-----------------------------------------------------------------------|-------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|
| Unit tests fail with `assert '0.7.0' == '0.6.0'` (or similar SemVer)   | Wiring test pins a literal package version                  | Assert against `api.app._API_VERSION` (BUG-CC-04); do not hard-code SemVer in health/app/build-info tests |
| `CASCOR_LOG_LEVEL` no effect                                          | Set after import                                            | Set env var before any `import`                                                                           |
| CLI and `server.py` disagree on candidate epoch counts, or a local run will not match a WS-6 golden | BLAS width: the default is 2, the golden lanes export 1, or `OMP` / `MKL` / `OPENBLAS` `_NUM_THREADS` was set after numpy/torch loaded. For CLI-vs-service epoch drift, first check that `max_epochs` and `output_epochs` are both set (AGENTS.md Hazards) | Set `JUNIPER_CASCOR_BLAS_THREADS` (or those three variables) before Python starts, the same way on both entry points. `0` / `off` / `none` leaves the runtime default. See [BLAS thread width](install/REFERENCE.md#blas-thread-width) |
| Logger pickle error                                                   | Logger in `__getstate__`                                    | Exclude logger from pickle state                                                                          |
| `Unrecognized activation function name during deserialization`        | Activation name missing from `ActivationWithDerivative` map | Add matching key to `src/utils/activation.py` `ACTIVATION_MAP` (function `__name__` or module class name) |
| HDF5/pickle restore changed activation unexpectedly (legacy behavior) | Previous fallback-to-ReLU behavior no longer applies        | Use only supported activation names; unknown names now fail fast with `ValueError`                        |
| GPU tests skipped                                                     | No CUDA or flag missing                                     | `pytest --gpu` on GPU machine                                                                             |
| Long tests skipped                                                    | Flag not passed                                             | `pytest --run-long`                                                                                       |
| CodeQL missing on a PR targeting `develop`                            | `codeql.yml` `pull_request` filter is `main` only           | Retarget at `main`, push to `develop`, or wait for the Monday 06:00 UTC cron                              |
| `@claude` comment, green Claude Code run, no reply                    | Substring `if` matched; action wanted a bounded phrase, or the event was `issues` `assigned` | Put `@claude` alone in a new comment, a submitted review, or a newly opened issue. See [Claude Code workflow](ci_cd/MANUAL.md#claude-code-workflow) |
| HDF5 load fails                                                       | Corrupted or version mismatch                               | `python -m snapshots.snapshot_cli verify snapshot.h5`                                                     |
| NaN in training                                                       | LR too high or bad data                                     | Reduce `learning_rate`, check tensors                                                                     |
| C7 `f1`/`roc_auc` always `null` on history rows                       | Within-pass `output_epoch` rows, or eval metrics disabled   | Read terminal `kind="training_step"` rows; ensure `JUNIPER_CASCOR_EVAL_METRICS_ENABLED` is not `0`/`false` |
| C7 scalars `null` with `eval_metrics.undefined` set                   | `empty_batch` / `single_class` / `invalid_output` on eval split | Check labels have ≥2 classes and finite outputs; see [C7 API notes](api/JUNIPER_CASCOR_API_REFERENCE.md#c7-scalar-evaluation-metrics) |
| Server refuses to start with `NonLoopbackBindError`                   | `JUNIPER_CASCOR_HOST` is non-loopback without a bind attestation | Bind `127.0.0.1` for local/dev, or set `JUNIPER_CASCOR_LOOPBACK_PUBLISH_ATTESTED=true` (loopback-only host publish) or `JUNIPER_CASCOR_AUTH_PROXY_ATTESTED=true` (fronting authenticating proxy) after verifying it |
| Server refuses to start with `AuthPostureError` / CRITICAL auth posture | `JUNIPER_CASCOR_REQUIRE_AUTH=true` and keys missing/blank (incl. empty `_FILE`) | Provision a real `JUNIPER_CASCOR_API_KEYS` / non-empty `*_FILE`, or set `REQUIRE_AUTH=false` only for bare/dev |
| Protected routes open / boot WARNING "running OPEN" with compose secrets | Empty/whitespace `JUNIPER_CASCOR_API_KEYS_FILE` (compose `_FILE`-only); `get_secret()` returns `""` with no env fallback | Put a real key in the secret file; set `JUNIPER_CASCOR_REQUIRE_AUTH=true` so empty secrets fail boot |
| WebSocket closes during connect with `1013`                           | Global, per-IP, or `/ws/control` per-identity cap reached   | Raise the relevant `JUNIPER_CASCOR_WS_MAX_CONNECTIONS_*` cap only after checking expected clients and worker fleet size |
| Many `/ws/control` clients with blank `X-API-Key` hit `1013` together | Whitespace-only keys would share one identity digest        | `ws_identity_key` strips before the falsy check, so blanks are anonymous — send a real key (or omit the header) if you need a per-identity budget |
| `/ws/control` drops after sending `[]` / a bare string / `null`       | Non-object JSON reaching `msg.get` would kill the recv loop  | The dict guard returns an `invalid_message` ack and keeps commanding — only malformed JSON closes `1003` |
| WS heartbeat/idle test raises `TypeError` in `asyncio.sleep`/`wait_for`, or knobs ignored | Bare `MagicMock` / string on `app.state.settings` timing attrs; `_numeric_setting` falls back to defaults | Put a real `Settings` or numeric `SimpleNamespace` on `app.state.settings`; pin the helper with `pytest … -k numeric_setting` |
| Responses missing `Strict-Transport-Security` behind HTTPS            | TLS terminator omitted `X-Forwarded-Proto: https`           | Forward `X-Forwarded-Proto: https` — HSTS is conditional on that header only |
| Large `POST`/`PUT`/`PATCH` returns **413** `Request body too large`   | Body exceeded 10 MiB (`_PROJECT_API_MAX_REQUEST_BODY_BYTES`) | Shrink the JSON payload, use a dataset generator / staged data, or split the upload; do not raise the cap casually |
| Body-limit middleware "passes" an under-declared `Content-Length`     | Stream-read gated on `content_length is None` (CR-024 regression) | Always stream-read mutating methods after the oversized-declared early reject; pin with `TestRequestBodyLimitMiddleware` |
| `POST`/`DELETE` `/v1/network` returns 409 while paused or replaying   | Parked training thread, replay session, or snapshot investigation still owns the model | `stop` training, end replay (`replay/control` `action=stop`), or retrain/reset out of Investigating before create/delete |
| `POST /v1/training/start` with `inline_data` returns `422` on lengths | `train_x`/`train_y` (or `val_*`) row counts differ, or only one of `val_x`/`val_y` | Align sample counts; send both val arrays or omit both — see [InlineDataset alignment](api/JUNIPER_CASCOR_API_REFERENCE.md#post-v1trainingstart) |
| `POST /v1/training/start` → 409 mentioning Investigating / replaying  | FSM still in snapshot inspect or replay mode                | Retrain/resume out of Investigating, or `replay/control` `action=stop`, then start again |
| `POST /v1/training/start` → 409 `[start_fresh_required]`; previous dataset label stays | Continue start (`start_fresh` false or omitted) staged a dataset wider than the current network; the reload refuses before bind | Retry refuses the same way. Send `start_fresh: true` (rebuilds from the dataset and keeps applied params) or use a live dataset swap to grow. See [start_fresh](api/JUNIPER_CASCOR_API_REFERENCE.md#post-v1trainingstart) |
| Start fresh restores engine defaults (`output_epochs` 10000, `max_hidden_units` 10) | The rebuild did not re-apply `get_training_params()` (minus `epochs_max` and the `auto_snap_*` flags) after create-on-start; the start body still wins on overlap | Carry is `_reapply_carried_params_locked`. Pin with `src/tests/unit/api/test_start_fresh_carries_params.py` |
| `POST /v1/training/stop` → 409                                        | Stop attempted while `Investigating` / `Replaying`          | Exit Investigating via snapshot retrain/resume; stop replay first — stop is not permissive in those states |
| `state_machine.status` stays `PAUSED` beside `training_state` `Completed`; start → 409 "while paused", then resume and start → 409 "already in progress" (juniper-cascor 0.10.0 to 0.13.0) | The pause landed after the fit's last interrupt checkpoint; the fit returned and `mark_completed` refused `PAUSED` | `stop` or `reset`, then start. Current code settles such a run `COMPLETED` (`mark_completed` accepts `PAUSED`), and a resume then answers 409. Pin: `src/tests/unit/api/test_lifecycle_paused_fit_return.py` |
| `WARNING` "A training run … after a newer run took over the lifecycle"   | Two fits overlapped: a run was started after `shutdown()` dropped the executor while an older fit was alive (its join timed out). The service calls `shutdown()` only as it exits, so only in-process callers (tests) see this | Expected and handled: the stale fit leaves the FSM, `training_state`, the final score, the terminal session counter and the monitor session to the newer run. See [API_SCHEMAS.md](api/API_SCHEMAS.md#training-failure-propagation-and-ownership) |
| After a stop then a start, the stopped run trained on to its end and counted a successful session, and the new run began only then; `training_state` `Completed` beside `state_machine.status` `STOPPED` showed only between the old run's settle and the new run's `START` (juniper-cascor 0.5.0 to 0.13.0) | The start cleared the stop signal before the old fit reached its next interrupt checkpoint (the stop-then-start race; canopy's Restart takes this path) | Nothing to recover: the next start runs. Current code keeps the stop: a start gives its own run a fresh signal and each run watches the one it was accepted with (`_stop_event_for_new_run_locked`). Pin: `src/tests/unit/api/test_lifecycle_stop_then_start.py` |
| After a stop, a start answers `200` but `training_active` stays `false` and `state_machine.status` stays `STOPPED` | The stopped fit has not reached its next interrupt checkpoint (at most 25 output epochs apart, or once per grow iteration), so the new run is queued behind it on the single training worker. Every further start in that window queues another run | Wait: the new run starts once the stopped fit has unwound, and a stop sent meanwhile reaches the queued runs too. A fit that reaches no further checkpoint and does not return holds the worker, and every queued run, until the service restarts (known, not fixed) |
| Snapshot restore/retrain/resume → 409 during replay                   | Route preflights `Started` / `Paused` / `Replaying`         | Stop replay via `replay/control` `action=stop` (or stop training) before restore/retrain/resume |
| `PATCH /v1/training/params` → 404 on a bad candidate-pool triple      | Typed `InvalidCandidatePoolError` collapsed into bare `ValueError` | The route maps that subclass to **422** with the violation string; keep the `except InvalidCandidatePoolError` clause ahead of `except ValueError` |
| Live dataset swap / staged reload fails with train sample mismatch    | juniper-data artifact arrays not 2-D or X/y counts differ   | Fix the upstream artifact; `_reload_dataset` rejects partial `X_test`/`y_test` and non-2-D trains |
| Staged canopy start fails with unknown generator `spirals`/`moons`    | Config reached juniper-data without `_translate_staged_config` | Ensure reload / live-swap goes through the lifecycle translate (`spirals`→`spiral`, `moons`→`moon`) |
| Worker handshake closes with `4008`                                   | `worker_id` failed `validate_register` regex/type checks     | Use a 1–64 char alphanumeric/`_`/`-` id starting alphanumeric; treat it as a display name only |
| Worker registry admission closes with `4013`                          | Worker registry at capacity                                  | Reduce fleet size or raise the registry limit after checking expected worker count |
| Worker `task_result` rejected / task stays pending                    | Wrong `worker_id` vs `assigned_worker_id`, or a bad tensor manifest | Ensure only the assignee submits; fix manifest `shape`/`dtype` (non-dict entries / empty `weights` are validation errors) |
| Candidate round stalls ~120s after a bad worker `task_result`         | Schema/tensor reject left the task assigned until reassignment | `_reject_and_requeue_task` frees the worker and requeues immediately — check worker logs for validation errors |
| Candidate round stalls ~120s while the worker still heartbeats after a bad frame | Soft binary abort left the worker busy (CONC-10 cannot reap) | `abort_in_flight_result` frees + requeues text/oversized/decode failures immediately — inspect the worker `error` JSON |
| Candidate round stalls ~120s after a worker socket drops mid-result | In-flight task left assigned by the disconnect teardown | `handle_worker_disconnect` requeues clean closes immediately (log `requeued after worker … disconnect`); check worker/process exit and registry deregister logs |
| Candidate round stalls ~120s after `task_assign` while the worker still heartbeats | Dispatch `send_json`/`send_bytes` failed after `get_next_assignment`, leaving the worker busy | `requeue_after_dispatch_failure` frees + requeues immediately — grep for `Dispatch send failed for task` warnings |
| Hidden-unit growth picks a near-random remote candidate | A `success=true` `task_result` was accepted with a missing/empty `weights` tensor | `submit_result` rejects success-without-weights ahead of `validate_tensors`; inspect worker result envelopes and the coordinator reject log |
| Remote workers stay busy after a cancelled candidate round | `cancel_round` cleared pending maps but left registry `active_task_id` set | `cancel_round` captures busy workers before the clear and calls `complete_task(..., success=False)` per worker; if capacity is still stuck, check the worker's `active_task_id` in `/v1/workers` |
| Reconnected worker trips duplicate/perfect correlation anomalies      | Anomaly history surviving deregister under recycled IDs      | Teardown calls `AnomalyDetector.clear_worker`; see the worker-stream `finally` and `test_disconnect_clears_anomaly_history` |
| Companion auto-start leaves a port conflict / atexit double-terminate | A failed health probe left a stale `_active_services` entry or an open log FD | `service_launcher` terminates, removes the entry in a `finally`, and closes the log handle in `ManagedService.terminate`; restart cascor after a failed companion boot |
| Auth open / keys missing despite a `_FILE` mount                      | Unreadable secret file fell through to an unset env var       | Fix mount permissions, or set the plain `JUNIPER_CASCOR_API_KEYS` env var as the fallback |
| Dependabot bumps `websockets` but app code never imports it           | Transitive pin from `uvicorn[standard]`                     | Review as transport-only; confirm lock `# via uvicorn`, sync `conf/requirements-pip.txt` / `conf/requirements_ci.txt`, run WebSocket suites |
| After a `websockets` major bump, clients see half-open sockets        | App closed with reserved code `1006` (rejected on the wire) | Close with `1011` (or another allowed code); see C3 heartbeat contract in `training_stream.py` / `control_stream.py` |
| Lock says `websockets==17.x` but `conf/requirements_*.txt` still lags | Skip commit re-resolves ranges; conf freezes are a separate edit (`#701`: locks `17.2`, conf stayed `17.1`) | Align conf pins with both locks when they must match; `conf/conda_environment_ci.yaml` is a third freeze |
| Conf `torch` moved; container image did not | Image pin is `ARG TORCH_VERSION` + the CPU lock header; torch is omitted from both locks | Bump the Dockerfile ARG and the header together, then regenerate both locks (Lockfile Freshness fails a `requirements.lock` resolved for another torch) |
| Golden / conformance tests collected but all skipped                  | Missing `--golden` / `--conformance` opt-in flags           | Pass the matching flag with `--slow --integration` (see `conftest.py`)                                                  |
| Golden lane red locally after green unit CI                           | Wrong interpreter/torch or multi-thread / xdist             | Match CI pins (3.13 + torch 2.11.0, serial, `CASCOR_NUM_PROCESSES=1`, single-thread BLAS)                               |
| Lockfile Freshness red; Update Lockfile green with no `[dependabot skip]` commit | `CROSS_REPO_DISPATCH_TOKEN` empty in Dependabot secret store | Register PAT under Dependabot secrets, or push a signed regen of both locks ([recipe](../notes/DEPENDENCY_UPDATE_WORKFLOW.md#regenerating-both-locks)) |
| Update Lockfile hard-fails on a human `pyproject.toml` PR             | Actions PAT missing/expired                                 | Restore Actions `CROSS_REPO_DISPATCH_TOKEN` or commit the regen in the PR |
| Publish workflow skipped / wrong package                              | Release tag prefix does not match workflow guard            | Use `v*`, `juniper-cascor-protocol-v*`, or `juniper-cascor-model-v*` — see [PyPI Publishing](ci_cd/MANUAL.md#pypi-publishing) |
| TestPyPI `400 File already exists` on publish                         | Dual trigger or concurrent upload of same version           | Publish via Release only (no `push: tags`); bump version to re-upload |
| Dependabot Twine major only updates `requirements_ci.txt`             | Freeze ≠ publish install; the conda freeze may lag           | See [Twine Pin Surfaces](ci_cd/MANUAL.md#twine-pin-surfaces); re-check metadata under Twine ≥ 7 |

---

## Cross-References

[Ecosystem Cheatsheet](https://github.com/pcalnon/juniper-ml/blob/main/docs/DEVELOPER_CHEATSHEET_JUNIPER-ML.md) | [juniper-cascor-client](https://github.com/pcalnon/juniper-cascor-client/blob/main/docs/DEVELOPER_CHEATSHEET.md) | [juniper-deploy](https://github.com/pcalnon/juniper-deploy/blob/main/docs/DEVELOPER_CHEATSHEET.md) | [Parent Ecosystem Guide](https://github.com/pcalnon/juniper-ml/blob/main/CLAUDE.md)

---
