# Configuration Reference

This document provides a comprehensive reference for all configuration options, environment variables, CLI arguments, and directory conventions in Juniper Cascor.

## Environment Variables

### JUNIPER_CASCOR_LOG_LEVEL and the other logging variables

Override the log level, and the other logging settings, at runtime without modifying code.

| Attribute | Value |
|-----------|-------|
| **Variable** | `JUNIPER_CASCOR_LOG_LEVEL` (deprecated: `CASCOR_LOG_LEVEL`; project-wide: `JUNIPER_LOG_LEVEL`) |
| **Type** | String: a level name or number |
| **Default** | `INFO` |
| **Valid Values** | `TRACE`, `VERBOSE`, `DEBUG`, `INFO`, `STATUS`, `AUDIT`, `WARNING`, `ERROR`, `CRITICAL`, `FATAL` |

**Log Level Hierarchy** (from most to least verbose):

| Level | Number | Description |
|-------|--------|-------------|
| `TRACE` | 1 | Maximum verbosity, detailed execution tracing |
| `VERBOSE` | 5 | Extended debug information |
| `DEBUG` | 10 | Debug messages for development |
| `INFO` | 20 | General informational messages |
| `STATUS` | 22 | Progress and state changes worth keeping at INFO and above |
| `AUDIT` | 25 | Records kept for audit |
| `WARNING` | 30 | Warning conditions |
| `ERROR` | 40 | Error conditions |
| `CRITICAL` | 50 | Critical errors requiring immediate attention |
| `FATAL` | 60 | Fatal errors causing application termination |

The same pattern names every other setting: `JUNIPER_CASCOR_LOG_MODE` (`custom` or `12factor`), `JUNIPER_CASCOR_LOG_DIR`, `JUNIPER_CASCOR_LOG_FILE`, `JUNIPER_CASCOR_LOG_FORMAT` (`text` or `json`) and `JUNIPER_CASCOR_LOG_CONSOLE`, each with a `JUNIPER_LOG_<PARAM>` project-wide form below it. The full precedence table, and the defaults under systemd, Kubernetes, a container, a checkout and an installed copy, are in `docs/source/REFERENCE.md` § Logging settings and their precedence.

**Usage Examples:**

```bash
# Quiet mode for production/benchmarking (less verbose)
export JUNIPER_CASCOR_LOG_LEVEL=WARNING
python main.py

# Debug mode for verbose output
export JUNIPER_CASCOR_LOG_LEVEL=DEBUG
python main.py

# Maximum verbosity for tracing execution
export JUNIPER_CASCOR_LOG_LEVEL=TRACE
python main.py

# Single command with environment override
JUNIPER_CASCOR_LOG_LEVEL=WARNING python main.py
```

**Notes:**

- The value is read each time a record is written, so a variable set after import still applies; `Logger.set_level(...)` outranks it
- `JUNIPER_CASCOR_LOG_LEVEL` wins over `CASCOR_LOG_LEVEL` when both are set; the deprecated name warns once
- An invalid value prints one notice on stderr and the `INFO` default is used
- The test suite sets `CASCOR_LOG_LEVEL=WARNING` by default to reduce output noise

### API Server Bind and WebSocket Guardrails

The FastAPI service reads these settings through `api.settings.Settings` with the `JUNIPER_CASCOR_` prefix. They apply to `src/server.py` and to `uvicorn api.app:create_app --factory ...` deployments.

| Variable | Type | Default | Purpose |
|----------|------|---------|---------|
| `JUNIPER_CASCOR_HOST` | String | `127.0.0.1` | Interface the API server binds. Loopback hosts (`127.0.0.0/8`, `::1`, `localhost`) always start. |
| `JUNIPER_CASCOR_PORT` | Integer | `8200` | API server listen port. |
| `JUNIPER_CASCOR_LOOPBACK_PUBLISH_ATTESTED` | Boolean | `false` | One of the two bind attestations required when `JUNIPER_CASCOR_HOST` is non-loopback, such as `0.0.0.0`. Setting it to `true` attests the port is reachable only via a loopback-only host publish. |
| `JUNIPER_CASCOR_AUTH_PROXY_ATTESTED` | Boolean | `false` | One of the two bind attestations required when `JUNIPER_CASCOR_HOST` is non-loopback. Setting it to `true` attests a fronting authenticating reverse proxy terminates access before the port. |
| `JUNIPER_CASCOR_API_KEYS` | CSV / JSON list | unset | API keys accepted in `X-API-Key`. When unset/blank, API-key auth is disabled (dev mode). |
| `JUNIPER_CASCOR_API_KEYS_FILE` | Path string | unset | Docker-secrets companion for `JUNIPER_CASCOR_API_KEYS`. `api.secrets.get_secret()` prefers an existing file over the plain env var and returns stripped contents — including `""` for empty/whitespace files (no env fallback). Settings injects that value only when `api_keys` is not already set; an empty file therefore leaves keys unset in the usual compose `_FILE`-only pattern. An **unreadable** file (`OSError` / `PermissionError`) instead falls through to the plain env var (fail-soft), as does a missing path or non-file. |
| `JUNIPER_CASCOR_RATE_LIMIT_ENABLED` | Boolean | `false` | Enable REST fixed-window rate limiting in `SecurityMiddleware`. |
| `JUNIPER_CASCOR_RATE_LIMIT_REQUESTS_PER_MINUTE` | Integer | `60` | REST requests per window when rate limiting is enabled. Keyed per API key when auth is on; per client IP when auth is off. |
| `JUNIPER_CASCOR_REQUIRE_AUTH` | Boolean | `false` | SEC-F01 intended auth posture. `false` = missing/blank keys WARN and the service runs open; `true` = missing/blank keys refuse boot with `AuthPostureError`. Set `true` wherever secrets are provisioned (composed juniper-deploy). |
| `JUNIPER_SKIP_AUTH_POSTURE_CHECK` | `1` / unset | unset | Escape hatch that skips `enforce_auth_posture` (logged loudly). Not a `JUNIPER_CASCOR_` setting — shared across Juniper services. |
| `JUNIPER_CASCOR_WS_MAX_CONNECTIONS_GLOBAL` | Integer | `200` | Stack-absolute WebSocket admission cap across `/ws/training`, `/ws/control`, and `/ws/v1/workers`. |
| `JUNIPER_CASCOR_WS_MAX_CONNECTIONS_PER_IDENTITY` | Integer | `5` | Per API-key identity admission cap for `/ws/control`. Keyed on `ws_identity_key` (a truncated HMAC of the **stripped** `X-API-Key`); blank/whitespace headers are anonymous. |
| `JUNIPER_CASCOR_WS_MAX_CONNECTIONS_PER_IP` | Integer | `5` | Per-source-IP cap for manager-routed sockets; useful as DoS dampening, but not an identity control behind Docker NAT. |
| `JUNIPER_CASCOR_WS_CONTROL_ALLOWED_ORIGINS` | JSON list / CSV | localhost canopy origins | `/ws/control` Origin allowlist. Accepts a JSON array or comma-CSV. Malformed JSON that is not a list fails soft to CSV splitting; empty entries are stripped. An empty string disables the allowlist (explicit opt-out). |
| `JUNIPER_WS_HEARTBEAT_INTERVAL_SEC` | Integer | `30` | Training/control application heartbeat interval (`Settings.ws_heartbeat_interval_sec`). Bound via an `AliasChoices` name — **not** the default `JUNIPER_CASCOR_` prefix. `<= 0` disables the heartbeat. |
| `JUNIPER_WS_HEARTBEAT_PONG_TIMEOUT_SEC` | Integer | `10` | Pong/liveness window after each ping (`Settings.ws_heartbeat_pong_timeout_sec`). Same `AliasChoices` binding. |

Handlers load these knobs (and the `/ws/control` `ws_control_idle_timeout_sec`, default `120`) through `_numeric_setting`, so non-numeric stubs cannot reach the asyncio timers — see [Defensive numeric settings](../api/JUNIPER_CASCOR_API_REFERENCE.md#defensive-numeric-settings-_numeric_setting).

**Startup bind guard:** `create_app()` enforces the bind guard during lifespan startup before background training starts. A non-loopback bind with neither `JUNIPER_CASCOR_LOOPBACK_PUBLISH_ATTESTED=true` nor `JUNIPER_CASCOR_AUTH_PROXY_ATTESTED=true` raises `NonLoopbackBindError` and logs a CRITICAL refusal (no warning-only mode). Prefer loopback for local development:

```bash
cd src
JUNIPER_CASCOR_HOST=127.0.0.1 JUNIPER_CASCOR_PORT=8200 python server.py
```

Use a non-loopback bind only when the port is fronted:

```bash
cd src
JUNIPER_CASCOR_HOST=0.0.0.0 \
JUNIPER_CASCOR_LOOPBACK_PUBLISH_ATTESTED=true \
python server.py
```

**WebSocket cap behavior:** over-cap WebSocket handshakes are closed with code `1013`. The global cap is the backstop that still works when Docker NAT collapses many callers to one bridge-gateway IP. The per-identity cap applies to `/ws/control` and is keyed on a non-reversible digest of the **stripped** `X-API-Key` (`ws_identity_key`); missing, empty, or whitespace-only keys are treated as anonymous so blank headers cannot self-DoS by sharing one identity bucket. Worker sockets are global-cap-only because a worker fleet can share one machine token and the worker id is assigned after admission.

**REST auth ↔ rate-limit ordering:** `SecurityMiddleware` (`src/api/middleware.py`) validates `X-API-Key` before calling `RateLimiter`. Invalid/missing keys return 401 without consuming a rate-limit slot. When `JUNIPER_CASCOR_RATE_LIMIT_ENABLED=true` and auth is configured, each key has its own 60/min window by default; open auth (`API_KEYS` unset/`[]`) keys by client IP instead. 429 responses include `Retry-After` and `X-RateLimit-*`. Health, docs, and `/metrics` paths are exempt so probes stay up after a saturated client. Details: [API Authentication](../api/JUNIPER_CASCOR_API_REFERENCE.md#authentication).

**Worker anomaly history:** on `/ws/v1/workers` disconnect, session teardown clears that worker's `AnomalyDetector` history (`clear_worker`) so reconnect churn cannot grow `_worker_history` without bound or let a recycled `worker_id` inherit stale anomaly signals.

**ASGI transport dependency:** the service declares no `websockets` dependency in `pyproject.toml`.
It comes in through `uvicorn[standard]` (API extra) and is pinned in `requirements.lock` as `# via uvicorn` (the same pin is copied into `requirements-cpu.lock`).
Application handlers speak FastAPI/Starlette WebSockets only (`src/api/websocket/`).
When `websockets` moves (including major lines such as 16 → 17, and including a lock regen that moves it without listing it in Dependabot's table):

- Confirm Python ≥ 3.12 still holds (websockets 17 requires ≥ 3.11; this repo is already stricter).
- Compare `requirements.lock` and `requirements-cpu.lock` (the regen derives the CPU lock with `--constraint`) with `conf/requirements-pip.txt` and `conf/requirements_ci.txt`.
  Those conf files are a separate edit.
  On [#701](https://github.com/pcalnon/juniper-cascor/pull/701) the skip commit set both locks to `websockets==17.2` while the conf freezes stayed at `17.1`.
  `conf/conda_environment_ci.yaml` is a third freeze.
- Treat the change as transport-only unless CI WebSocket suites fail — see [ASGI WebSocket transport](../api/JUNIPER_CASCOR_API_REFERENCE.md#asgi-websocket-transport).

### Lifecycle evaluation metrics (C7)

| Variable | Type | Default | Purpose |
|----------|------|---------|---------|
| `JUNIPER_CASCOR_EVAL_METRICS_ENABLED` | Boolean env flag | `true` | Compute F1 / precision / recall / ROC-AUC once per training step over the eval split. Surfaced on `GET /v1/metrics`, `GET /v1/metrics/history`, and WS `metrics` frames. |

This flag is read by `TrainingLifecycleManager` via `_env_flag` (`src/api/lifecycle/manager.py`) — it is **not** a `api.settings.Settings` field. Accepted truthy values: `1`, `true`, `yes`, `on` (case-insensitive). Set `0` / `false` / `no` / `off` to disable. Distinct from `JUNIPER_CASCOR_METRICS_ENABLED` (Prometheus). Operator detail: [C7 scalar evaluation metrics](../api/JUNIPER_CASCOR_API_REFERENCE.md#c7-scalar-evaluation-metrics).

**Boot-time auth posture (SEC-F01):** after the bind guard, the lifespan calls `juniper_service_core.enforce_auth_posture(settings.api_keys, require_auth=settings.require_auth, service_name="juniper-cascor")` before serving. Blank or whitespace-only keys count as unset (the empty Docker-secret footgun). Outcomes:

| `JUNIPER_CASCOR_REQUIRE_AUTH` | Keys configured? | Boot result |
|------------------------------|------------------|-------------|
| `false` (default) | No / blank | WARNING that cascor is running OPEN; process continues (bare/dev) |
| `false` (default) | Yes | Quiet pass |
| `true` | No / blank | CRITICAL + `AuthPostureError` — uvicorn startup fails |
| `true` | Yes | Quiet pass |

```bash
# Fail-closed deploy posture (secrets provisioned)
cd src
JUNIPER_CASCOR_REQUIRE_AUTH=true \
JUNIPER_CASCOR_API_KEYS='["prod-key-here"]' \
python server.py

# Compose secret mount — ensure the file has a real key, not a placeholder
# JUNIPER_CASCOR_API_KEYS_FILE=/run/secrets/juniper_cascor_api_keys
```

**Empty `_FILE` pitfall:** if `JUNIPER_CASCOR_API_KEYS_FILE` points at an existing but empty/whitespace-only file, `get_secret()` returns `""` and never reads `JUNIPER_CASCOR_API_KEYS`. Settings only injects a truthy secret, so compose stacks that set `_FILE` alone end up with unset keys. With `REQUIRE_AUTH=false` the service starts open behind a healthy `/v1/health`; with `REQUIRE_AUTH=true` boot fails. Fill the secret file (or unset `_FILE`).

## BLAS thread width

`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `OPENBLAS_NUM_THREADS` are read once, when that BLAS library first loads. Candidate workers are `forkserver` processes, so they inherit the pool and cannot resize it later.

`configure_blas_threads()` in `src/parallelism/blas_threads.py` is the only production module that assigns those three names (the test conftests pin them separately, for xdist workers and benchmarks). It runs at the top of `src/main.py` (CLI) and in `src/api/__init__.py` (service), before `api.app` imports torch. `python server.py` and `uvicorn api.app:create_app` reach it by importing the `api` package.

| Variable | Type | Default | Purpose |
|----------|------|---------|---------|
| `JUNIPER_CASCOR_BLAS_THREADS` | Integer, or `off` / `none` | unset → width **2** | Width written into whichever of the three variables is still unset. |

Rules the helper actually applies (`src/tests/unit/test_blas_thread_policy.py`):

- Unset or blank (after strip) applies `2` with `os.environ.setdefault`. A value already exported for one of the three stays, including a width the juniper-ml experiment launcher exports from `runtime.blas_threads`. The return value is still the intended width; read the variable to see what won.
- `0`, `off`, and `none` (ASCII case-insensitive, surrounding whitespace stripped) set nothing and return `None`. That is the pre-2026-09-23 behaviour: the runtime's own default.
- Any other non-integer (`abc`, `2.5`) or integer below 1 (`-4`) is ignored. The process prints one line on stderr and uses 2. It does not raise. This runs before logging is configured.
- The helper does not set `VECLIB_MAXIMUM_THREADS` or `NUMEXPR_NUM_THREADS`.

**Why the default is 2.** Until 2026-09-23 the helper did nothing unless this variable was set. An earlier measurement (juniper-cascor#531) had found a capped candidate phase cost more wall time and ran more epochs, so the no-op matched the service, which had never capped at all. That wall-time penalty did not reproduce on current code.

The epoch-count channel is real. A training thread left at the runtime default (16 on a 16-core host) for the whole run moved a late `epochs_completed`. A cap of 2 reproduced the previous default's per-candidate counts, the winning candidate of every phase, and the final loss.

The Overtoad decision D1 (2026-09-23) put that cap on both entry points so the width is no longer an accident of which file started the process. The constructor's `torch.set_num_threads` pin binds only the constructing thread; the service trains on another thread.

This is separate from the per-worker oversubscription pin. Each candidate worker still calls `torch.set_num_threads(max(1, worker_thread_count))` (`worker_thread_count` default 1). The parent calls `torch.set_num_threads(max(2, worker_thread_count * 2))` in `cascade_correlation.py`. Those run on both paths and do not read these environment variables.

**Golden and conformance lanes** export `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, and `NUMEXPR_NUM_THREADS` as `1` before Python starts. An already-exported value wins, so those lanes stay at 1.

A local process that leaves the knob unset is width 2 and is not bit-comparable to them. Export the same three — and the two extras, when you use those backends — to `1` before the interpreter starts. See [WS-6 determinism contract](../ci_cd/MANUAL.md#determinism-contract-both-lanes).

```bash
# Default on both entry points. The variable must be set before Python starts.
JUNIPER_CASCOR_BLAS_THREADS=2 python main.py

# Leave the runtime's own width (pre-D1).
JUNIPER_CASCOR_BLAS_THREADS=off python server.py

# One variable already decided; the other two still receive the knob.
OMP_NUM_THREADS=1 JUNIPER_CASCOR_BLAS_THREADS=4 python server.py
```

Setting any of the three after numpy, torch, or scipy has loaded does not resize the pool already in this process. Forkserver children inherit whatever was in the environment at pool creation, so a late export misses them too.

## CLI Arguments

### Main Application (`src/main.py`)

Run the application from the `src/` directory:

```bash
cd src && python main.py [options]
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--profile` | Flag | `false` | Enable cProfile deterministic profiling |
| `--profile-memory` | Flag | `false` | Enable tracemalloc memory profiling |
| `--profile-output` | String | `./profiles` | Directory for profile output files |
| `--profile-top-n` | Integer | `30` | Number of top functions to display in profile output |

### Profiling Options

**cProfile Deterministic Profiling:**

```bash
# Basic profiling
python main.py --profile

# Custom output directory
python main.py --profile --profile-output ./my_profiles

# Show top 50 functions
python main.py --profile --profile-top-n 50
```

**Memory Profiling:**

```bash
# Basic memory profiling
python main.py --profile-memory

# With custom top-N allocation display
python main.py --profile-memory --profile-top-n 50
```

**External Sampling Profiler (py-spy):**

```bash
# Generate flame graph
./util/profile_training.bash

# Generate SVG flame graph
./util/profile_training.bash --svg

# Generate Speedscope JSON format
./util/profile_training.bash --speedscope
```

### Test Runner (`src/tests/scripts/run_tests.bash`)

Run tests from the `src/tests/` directory:

```bash
cd src/tests && bash scripts/run_tests.bash [options]
```

| Argument | Description |
|----------|-------------|
| `-u` | Run unit tests only |
| `-i` | Run integration tests only |
| `-m "marker"` | Run tests matching a specific marker (e.g., `spiral`, `correlation`) |
| `-v` | Verbose output |
| `-c` | Generate coverage report |
| `-j` | Run tests in parallel |
| `-f` | Re-run failed tests only |

**Examples:**

```bash
# All unit tests with coverage
bash scripts/run_tests.bash -v -c

# Spiral problem tests only
bash scripts/run_tests.bash -m "spiral"

# Parallel execution
bash scripts/run_tests.bash -j
```

### Benchmark Runner (`src/tests/scripts/run_benchmarks.bash`)

Run benchmarks from the `src/tests/scripts/` directory:

```bash
cd src/tests/scripts && bash run_benchmarks.bash [options]
```

| Argument | Description |
|----------|-------------|
| `-s` | Run serialization benchmarks only |
| `-q`, `--quiet` | Quiet mode (sets `CASCOR_LOG_LEVEL=WARNING`) |
| `-n N` | Number of iterations |

**Examples:**

```bash
# All benchmarks
bash run_benchmarks.bash

# Serialization only
bash run_benchmarks.bash -s

# Quiet mode with 10 iterations
bash run_benchmarks.bash -q -n 10
```

## Configuration Files

### conf/conda_environment.yaml

Conda environment specification for the project.

**Purpose:** Defines all Python dependencies and their versions for reproducible environments.

**Usage:**

```bash
# Create environment from file
conda create --name JuniperCascor --file conf/conda_environment.yaml

# Export current environment
conda list --export > conf/conda_environment.yaml
```

**Key Dependencies:**

| Package | Purpose |
|---------|---------|
| `torch` | PyTorch for tensor operations and neural networks |
| `numpy` | Numerical computing |
| `pytest` | Test framework |
| `pyyaml` | YAML configuration parsing |

### src/log_config/logging_config.yaml

YAML logging configuration for the `juniper` stdlib logger, loaded by Python's `logging.config.dictConfig`. It ships inside the `log_config` package, so a checkout, the wheel and the image all read the same file. The code applies it with the class Logger's settings:

- The `juniper` logger's `level` is a default only: `JUNIPER_CASCOR_LOG_LEVEL`, `JUNIPER_LOG_LEVEL` and the deprecated `CASCOR_LOG_LEVEL` outrank it, and the logger filters at the resolved level.
- Handlers carry no level, so the logger level decides which records pass.
- `UtcFormatter` stamps every record in ISO 8601 UTC with milliseconds, `2026-09-22T03:27:56.045Z`, as every cascor writer does.
- `handler_file` writes the process's own file, `juniper_cascor.<pid>.log` in the resolved log directory; its `filename` is not used. In 12-factor mode (`JUNIPER_CASCOR_LOG_MODE=12factor`, the default under systemd, Kubernetes or a container) it is removed and records go to stdout only.

**Structure:**

```yaml
version: 1
disable_existing_loggers: False
formatters:
  formatter_console:
    class: log_config.logger.logger.UtcFormatter
    format: "[%(filename)s:%(lineno)d] (%(asctime)s) [%(levelname)s] %(message)s"
  formatter_file:
    class: log_config.logger.logger.UtcFormatter
    format: "[%(filename)s: %(funcName)s:%(lineno)d] (%(asctime)s) [%(levelname)s] %(message)s"
handlers:
  handler_console:
    class: logging.StreamHandler
    formatter: formatter_console
    stream: ext://sys.stdout
  handler_file:
    class: logging.FileHandler
    formatter: formatter_file
    filename: juniper_cascor.log
    encoding: utf-8
    mode: a
loggers:
  juniper:
    level: INFO
    handlers: [handler_console, handler_file]
    propagate: False
root:
  handlers: [handler_console, handler_file]
  level: ERROR
```

**Customization:**

- Change handler `level` values to adjust verbosity per output
- Modify `format` strings to include/exclude log fields
- Update `filename` to change log file location

### conf/script_util.cfg

Shell configuration file sourced by utility scripts.

**Purpose:** Defines global constants for bash utility scripts.

**Key Constants:**

| Constant | Description |
|----------|-------------|
| `JUNIPER_PROJECT_NAME` | Project name (`Juniper`) |
| `JUNIPER_APPLICATION_NAME` | Application name (`JuniperCascor`) |
| `JUNIPER_APPLICATION_VERSION` | Current version |
| `DATA_DIR_NAME` | Data directory name (`data`) |
| `LOGGING_DIR_NAME` | Logs directory name (`logs`) |
| `IMAGES_DIR_NAME` | Images directory name (`images`) |
| `SOURCE_DIR_NAME` | Source directory name (`src`) |

**Usage in scripts:**

```bash
#!/usr/bin/env bash
source "${PROJECT_ROOT}/conf/script_util.cfg"

echo "Project: ${JUNIPER_PROJECT_NAME}"
echo "Data directory: ${ROOT_PROJECT_DIR}/${DATA_DIR_NAME}"
```

## JuniperData Configuration

JuniperData is the dataset management service that provides training data to Juniper Cascor.

### JuniperDataClient Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `base_url` | `http://localhost:8100` | JuniperData API base URL |
| `timeout` | `30` | Request timeout in seconds |

### API Endpoints

The JuniperDataClient uses the following API endpoints:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/datasets` | GET | List available datasets |
| `/v1/datasets/{id}/artifact` | GET | Download dataset artifact |

### Configuration Examples

**Default Configuration:**

```python
from juniper_data_client import JuniperDataClient

# Uses default base_url (http://localhost:8100) and timeout (30s)
client = JuniperDataClient()
```

**Custom Configuration:**

```python
from juniper_data_client import JuniperDataClient

# Custom base URL and timeout
client = JuniperDataClient(
    base_url="http://juniper-data.example.com:8100",
    timeout=60
)
```

### Notes

- The JuniperData URL is configured via the `JuniperDataClient` constructor
- Default timeout is 30 seconds for all API requests
- No environment variable override is currently available; configuration is done programmatically

## Directory Conventions

### Project Directory Structure

| Directory | Purpose | Git Status |
|-----------|---------|------------|
| `data/` | Training data, datasets | `.gitignore` |
| `logs/` | Application log files | `.gitignore` |
| `reports/` | Test and coverage reports | `.gitignore` |
| `images/` | Generated visualizations and plots | Tracked |
| `cascor-snapshots/` | Snapshot artifacts, all tiers (repo root; was `src/cascor_snapshots/`) | `.gitignore` |
| `profiles/` | Profiling output files | `.gitignore` |

### data/

**Purpose:** Storage for training datasets and generated data files.

**Contents:**

- Spiral dataset files
- Custom training data
- Preprocessed tensors

**Notes:**

- Create directory if it doesn't exist: `mkdir -p data/`
- Files in this directory are not committed to git

### logs/

**Purpose:** Application log file storage.

**Default Log File:** `juniper_cascor.<pid>.log`, one per process, rotated as `juniper_cascor.<pid>.log.1` and so on. Only custom mode writes a file; 12-factor mode writes stdout.

**Location Configuration:**

`JUNIPER_CASCOR_LOG_DIR` (or `JUNIPER_LOG_DIR`) chooses the directory and `JUNIPER_CASCOR_LOG_FILE` the name; `{pid}` in the name is replaced with the process ID. The defaults are constants in `src/cascor_constants/constants.py`:

```python
_PROJECT_LOG_FILE_NAME = "juniper_cascor.{pid}.log"
_PROJECT_LOG_DIR_CONSTANT  # <repo>/logs in a checkout or the image; $XDG_STATE_HOME/juniper/juniper-cascor/logs when installed
```

### reports/

**Purpose:** Generated test and analysis reports.

**Contents:**

- `htmlcov/` - HTML coverage reports
- `coverage.xml` - XML coverage for CI/CD
- `junit.xml` - JUnit test results

**Generation:**

```bash
# Generate coverage reports
cd src/tests && bash scripts/run_tests.bash -c

# View HTML report
open reports/htmlcov/index.html
```

### images/

**Purpose:** Generated visualizations and plots.

**Contents:**

- Spiral dataset visualizations
- Training progress plots
- Network architecture diagrams

### snapshots/

**Purpose:** HDF5 network serialization files.

**Usage:**

```python
# Save network
network.save_to_hdf5("./snapshots/network.h5")

# Load network
loaded = CascadeCorrelationNetwork.load_from_hdf5("./snapshots/network.h5")
```

**CLI Tools:**

```bash
python -m snapshots.snapshot_cli save network.pkl snapshot.h5
python -m snapshots.snapshot_cli load snapshot.h5
python -m snapshots.snapshot_cli verify snapshot.h5
python -m snapshots.snapshot_cli list ./snapshots/
```

## Logging Configuration

### Custom Log Levels

Juniper Cascor extends Python's standard logging with custom levels:

| Level | Number | Method | Use Case |
|-------|--------|--------|----------|
| `TRACE` | 1 | `logger.trace()` | Detailed execution tracing |
| `VERBOSE` | 5 | `logger.verbose()` | Extended debug output |
| `FATAL` | 60 | `logger.fatal()` | Unrecoverable errors |

### Programmatic Configuration

```python
from log_config.log_config import LogConfig
from log_config.logger.logger import Logger

# Use class methods for early logging (before configuration)
Logger.info("Starting application")
Logger.debug("Debug message")

# Configure logging
log_config = LogConfig(
    _LogConfig__log_level_name="DEBUG",
    _LogConfig__log_file_name="custom.log",
    _LogConfig__log_file_path="./logs/"
)

# Get configured logger instance
logger = log_config.get_logger()
logger.trace("Trace level message")
logger.verbose("Verbose level message")
```

### Log Format Placeholders

| Placeholder | Description |
|-------------|-------------|
| `%(filename)s` | Source file name |
| `%(lineno)d` | Line number |
| `%(funcName)s` | Function name |
| `%(asctime)s` | Timestamp |
| `%(levelname)s` | Log level name |
| `%(message)s` | Log message |

### Console vs File Formatting

- **Console:** `[filename:line] (timestamp) [LEVEL] message`
- **File:** `[filename: function:line] (timestamp) [LEVEL] message`

The file format includes function names for better debugging context.

## Type Checking and Linting

### mypy Configuration

```bash
cd src && python -m mypy cascade_correlation/ candidate_unit/ --ignore-missing-imports
```

### flake8 Configuration

```bash
cd src && python -m flake8 . --max-line-length=512 --extend-ignore=E203,E266,E501,W503
```

### black (Format Checking)

```bash
cd src && python -m black --check --diff .
```

### isort (Import Sorting)

```bash
cd src && python -m isort --check-only --diff .
```

### trunk (All-in-One)

```bash
trunk check
```

## Quick Reference

### Common Commands

```bash
# Run application
cd src && python main.py

# Run with profiling
cd src && python main.py --profile

# Run tests
cd src/tests && bash scripts/run_tests.bash

# Run benchmarks (quiet mode)
cd src/tests/scripts && bash run_benchmarks.bash -q

# Set log level
export JUNIPER_CASCOR_LOG_LEVEL=WARNING
```

### Environment Variable Summary

| Variable | Description | Example |
|----------|-------------|---------|
| `JUNIPER_CASCOR_LOG_LEVEL` | Override log level (deprecated: `CASCOR_LOG_LEVEL`) | `WARNING`, `DEBUG`, `TRACE` |
| `JUNIPER_CASCOR_LOG_MODE` | `custom` (console plus a file per process) or `12factor` (stdout only) | `custom` |
| `JUNIPER_CASCOR_LOG_DIR` | Directory for `juniper_cascor.<pid>.log` in custom mode | `/var/log/juniper` |

### Default Paths

| Item | Default Path |
|------|--------------|
| Log file | `./logs/juniper_cascor.<pid>.log` (custom mode) |
| Logging config | `./src/log_config/logging_config.yaml` |
| Snapshots | `./snapshots/` |
| Profiles | `./profiles/` |
| Coverage HTML | `./src/tests/reports/htmlcov/` |
| JuniperData API | `http://localhost:8100` |
