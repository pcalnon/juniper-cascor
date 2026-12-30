# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.1] - 2026-12-30

### Added

- **`cascor_constants` carries `_PROJECT_MODEL_CANDIDATE_RESULT_MAX_WEIGHT_MAGNITUDE` (20.0)**, the mirror of the
  bound juniper-cascor's two candidate result checks use from 0.17.1 (juniper-cascor#856; design note
  `notes/JUNIPER_2026-12-29_JUNIPER-CASCOR_CANDIDATE-WEIGHT-BOUND.md`). Nothing in this package reads it:
  `CandidateUnit` trains as in 0.3.0.

### Changed

- **`juniper-logging` is admitted up to `<0.3.0`** (was `<0.2.0`). juniper-logging 0.2.0 changes one thing: an unset
  mode is `12factor` under systemd only when `JOURNAL_STREAM` names the process's own stdout or stderr, so a process
  that merely inherited `INVOCATION_ID` (an IDE terminal, an agent session, a `nohup` launch) defaults to `custom`.
  No code here changes, and every route that names a mode still outranks the default. Under `<0.2.0`, pip could not
  install juniper-logging 0.2.0 beside this package.

## [0.3.0] - 2026-12-27

### Changed

- **LR-31's eight layers decide every logging setting, and a test checks the whole table, against the built wheel
  too** (juniper-ml logging plan PR 2.7; LR-33, LR-73, LR-95, ruling C3). The logger passes juniper-logging's resolver
  two more layers: a project config mapping, `Logger._project_config_settings` (layer 6, empty unless a host sets it),
  and juniper-logging's project constants, `_PROJECT_LOG_CONSTANTS` (layer 8: level `INFO`, file
  `juniper_cascor.{pid}.log`, format `text`, console on, mode by `default_mode()`, directory by `default_log_dir`).
  cascor's own constants stay layer 7; it has none for mode, format and console, so juniper-logging's defaults decide
  those. `test_logging_precedence.py` runs `juniper_logging.testing.precedence_cases()` (each adjacent pair of layers
  both ways, all eight together, each alone, and cascor#814) through cascor's own route for each layer and the real
  emit path; the model package's CI build job also runs it against the installed wheel. The reference documents the
  table, every variable, the level numbers and each context's defaults.

- **A candidate's per-epoch records are DEBUG, and a training call's `display_frequency` decides its progress
  records** (juniper-ml logging plan PR 2.6; LR-64, LR-65). `Forward pass`, `Calculating correlation`, `Correlation
  result` and `Final correlation effectiveness` were INFO, four records per candidate per epoch; at INFO a pool of 16
  candidates trained for 400 epochs wrote about 25,600 of them. The progress record (`Epoch N - Norm Output`) stays
  INFO. `train_detailed` rebuilt its progress checker from the unit's own `display_frequency`, so the
  `display_frequency` a call passed did nothing; the call's value decides now. `display_frequency` on `train` and
  `train_detailed` defaults to `None`, which uses the unit's (it defaulted to the constant, which the checker ignored).

- **Every log record carries an ISO 8601 UTC timestamp with milliseconds** (juniper-ml logging plan PR 2.5; LR-50,
  LR-53). `(2026-09-22 03:27:56)` in local time becomes `(2026-09-22T03:27:56.045Z)` in UTC, juniper-logging's stamp,
  on the class path's console and file records, on the logging YAML's console and file records (which had
  `%y-%m-%d %H:%M:%S` and `%Y-%m-%d %H:%M:%S`), and on the service's text records (which had
  `2026-09-22 03:27:56,045` in local time). `Logger._tsp` takes the time in UTC, `_PROJECT_LOG_DATE_FORMAT` is
  `%Y-%m-%dT%H:%M:%S.%fZ` with `%f` as milliseconds, and the stdlib paths use the new
  `log_config.logger.logger.UtcFormatter`. JSON records are unchanged. juniper-ml's log readers accept both stamps
  since juniper-ml#3176.

- **Two logging modes, and one log file per process with one rotation owner** (juniper-ml logging plan PR 2.3;
  LR-02, LR-07, LR-31, LR-37, LR-43, LR-44). `JUNIPER_CASCOR_LOG_MODE` (or `JUNIPER_LOG_MODE`) chooses; the default is
  `12factor` under systemd, Kubernetes or a container and `custom` elsewhere.
  - **12-factor mode writes stdout only and opens no file.** The class path prints as before, the `juniper` logger's
    file handler is removed, and the service's console moves to stdout with no file handler.
  - **Custom mode writes one file per process, `juniper_cascor.<pid>.log`** (was one `juniper_cascor.log` that every
    process appended to), rotated as `juniper_cascor.<pid>.log.1` and so on, 10 MB by 5 files. The class path, the
    `juniper` logger and the service's root logger all write it through one `RotatingFileHandler`, the only one that
    rotates it; the YAML path and the service install `log_config.logger.logger.ProcessFileHandler`, which hands its
    formatted lines to it. A forked child writes its own file. `{pid}` in `JUNIPER_CASCOR_LOG_FILE` is replaced with
    the process ID.
  - **`JUNIPER_CASCOR_LOG_LEVEL` outranks the logging YAML.** The YAML's `juniper` level (INFO) is now only the
    default below every logging variable, and its handlers carry no level (they filtered the console at ERROR and the
    file at DEBUG), so a VERBOSE record reaches the file at TRACE and both modes deliver the same records. The
    `juniper` logger follows the class level, including `Logger.set_level`. Records from the `juniper` logger now
    reach stdout at every level it admits, not only ERROR and above.
  - **The logging YAML moved to `src/log_config/logging_config.yaml` and ships with the package**, so an installed
    copy and the image read it; `conf/` was in neither, and they fell back to basic logging. The unread
    `conf/logging_config-CANOPY.yaml` is deleted.
  - The YAML path's file handler follows the class directory and file (`JUNIPER_CASCOR_LOG_DIR`, `Logger.set_dir`);
    the `log_file_path` and `log_file_name` passed to `Logger` or `LogConfig` no longer decide where it writes.

- **Each `CandidateUnit` has its own logger** (juniper-ml logging plan PR 2.2; LR-21, LR-86). A unit binds
  `Logger.bind("candidate_unit", level=...)`, a `BoundLogger` whose emit methods and `isEnabledFor` read the unit's own
  level, and whose directory, file, mode, format and console settings fall back to the class's when unset. Building a
  unit no longer calls `Logger.set_level`, so it no longer moves the class level or any other unit's: a unit built at
  WARNING after another at INFO prints no INFO (15 lines in 5 epochs before).
  - `CandidateUnit__log_level_name` defaults to `None`, which inherits the class level, so `JUNIPER_CASCOR_LOG_LEVEL`
    and `Logger.set_level` reach a unit that was not given a level. A unit given a level keeps it.
  - A disabled record from a unit returns before the frame and the timestamp are taken.

- **The class `Logger` takes its level table from juniper-logging and resolves its settings when it uses them**
  (juniper-ml logging plan PR 2.1; LR-10, LR-20, LR-32). STATUS (22) joins the table, with `Logger.status()` and
  `Logger.STATUS`. The level, directory and file name, and the mode, format and console settings that PR 2.3 puts to
  work, are read through juniper-logging's resolver the first time they are used and again after any class setter:
  the class setting, then `JUNIPER_CASCOR_LOG_<PARAM>` (or `CASCOR_LOG_LEVEL`, deprecated), then `JUNIPER_LOG_<PARAM>`,
  then the constant. A variable set after `import log_config` but before the first record now applies; one changed
  after that applies after `Logger.refresh_settings()`. New class setters and getters: `set_dir` / `get_dir`,
  `set_file` / `get_file`, `set_mode` / `get_mode`, `set_format` / `get_format`, `set_console` / `get_console`.
  - `Logger._log_level` and `Logger._logging_file` read the value resolved now; assigning one is the class setter, and
    deleting it clears the class setting. `_level_logger_config` and `_level_logger_name` stay readable, assignable and
    inert, as since P1.1 (LR-23).
  - `Logger.set_level(<number>)` sets that level. It fell back to the default before.
  - An unknown value in a logging variable no longer passes silently: one stderr line names the variable, and the
    constant applies.
  - New dependency: `juniper-logging>=0.1.1,<0.2.0` (stdlib-only).
  - The `juniper` logger gets a `NullHandler` when `log_config` is imported (LR-85).

## [0.2.0] - 2026-12-26

### Changed

- **`CandidateUnit` can keep each candidate's best epoch** (`CandidateUnit__weight_selection`, from juniper-cascor's
  design note `notes/JUNIPER_2026-12-24_JUNIPER-CASCOR_CANDIDATE-OBJECTIVE-AND-OPTIMIZER-METAPARAMETERS-DESIGN.md`
  §11 and §11.6). `"best"` returns the weights of the epoch at which the candidate's absolute correlation was highest;
  `"last"` returns the weights as training left them, bit for bit as before. The reported correlation is that of the
  weights returned. Any other value raises `ValueError`.
  - **The unit's default is `"last"`, so a caller that does not pass the argument gets the results it got before.**
    juniper-cascor-worker 0.7.0 builds its units without it and accepts any juniper-cascor-model `>=0.1.1`, so a
    default of `"best"` here would change that worker's results under every server. juniper-cascor's network passes
    its own default, `"best"`, explicitly.
- **The drift gate runs both ways** (juniper-ml logging requirement LR-70). `tests/test_drift.py` already failed when
  a package module differed from `src/` or had no `src/` counterpart; it now also fails when a module in an extracted
  directory exists in `src/` alone, which would otherwise ship nowhere (the way cascor#814's fixes did).

### Fixed

- **A `LogConfig` logger's `.verbose()`, `.trace()` and `.fatal()` reach its handlers** (cascor#679; juniper-ml logging
  requirement LR-16). `LogConfig` bound the custom `Logger` instance's level closures onto the `juniper` logger with
  `__get__`, which made the logger the closure's `message`: every such call its level admitted printed
  `--- Logging error ---` on stderr and lost the record, and even unbound the closure emitted through the custom
  instance's handlers instead of the `juniper` logger's. Each method now emits through the `juniper` logger, at its own
  level and handlers, naming the caller's line. The `juniper` logger's level and its handlers' thresholds still come
  from `conf/logging_config.yaml`, not `JUNIPER_CASCOR_LOG_LEVEL`; making them one setting is logging plan PR 2.3
  (LR-35).

## [0.1.1] - 2026-12-25

### Added

- **First CI coverage gate (per-file coverage rollout C-5).** `ci-cascor-model.yml` now
  measures statement coverage across all five shipped packages (`juniper_cascor_model`,
  `candidate_unit`, `utils`, `log_config`, `cascor_constants`) and runs the blocking
  `juniper-coverage-gap-map --enforce` step — failing the build when any source file is
  below 90% statement coverage or any sub-module's pooled (statement-weighted) coverage is
  below 95%. Previously the package ran a bare `pytest -v` with no coverage gate (the
  ecosystem's last no-gate outlier). See juniper-ml
  `notes/JUNIPER_ECOSYSTEM_PER_FILE_COVERAGE_ROLLOUT_SCOPING_2026-06-30.md`.

### Tests

- **`tests/test_drift.py` compares the logger too.** `_INTENTIONAL_DIVERGENCE` and
  `test_intentional_divergences_actually_differ` are retired: no file is allowlisted any more.
- **`tests/test_logger_level_814.py`** pins the #814 cases in a fresh process, with `JUNIPER_CASCOR_LOG_LEVEL=INFO`
  set before import: `set_level("ERROR")` and the three class attributes at `WARNING` stop `info()`, a unit built
  at `WARNING` prints no INFO, the same `(random_seed, candidate_index)` gives the same weights, and the default log
  directory is outside the environment. CI's build job runs it against the built wheel as well as the editable
  install.

- **Lifted the package to the ratified coverage bars** (overall 72% → 99%). Added
  real-instantiation coverage for the `Logger`/`LogConfig` bootstrap paths (custom-level
  registration, YAML `dictConfig` success + best-effort fallback, the already-configured
  short-circuit), TRACE-level candidate-training tests that exercise the level-gated
  diagnostic branches, `dill`/`columnar` optional-dependency import guards, and ported the
  drift-identical `candidate_unit` / `logger` / `utils` coverage suites from
  `juniper-cascor/src`. The CI test job now installs the `[full]` extra so the `utils`
  debug-helper paths are measured. No source files changed; existing tests untouched.

### Fixed

- **The level a host sets now decides what the logger prints** (juniper-cascor#814). `Logger.set_level(...)`, a
  `CandidateUnit` built with `CandidateUnit__log_level_name`, and assigning a level to `Logger._log_level` now stop
  records below it; in 0.1.0 only `JUNIPER_CASCOR_LOG_LEVEL` set before import did, so a unit built at `WARNING`
  printed four INFO lines per epoch (24 in 5 epochs). The logger is re-extracted from `juniper-cascor/src` as a pure
  copy, which also brings `src/`'s caller resolution from `f_back` (about 55 µs per emitted line at any stack depth,
  was 2 to 10 ms and growing with depth), and `is_valid_level` now rejects unknown levels. `_level_logger_config`,
  `_level_logger_name` and `_log_level` remain readable and assignable class attributes.
- **An installed copy no longer writes its log inside the environment.** The default directory was resolved from the
  install location (`<env>/lib/python3.x/logs/`); it is now `$XDG_STATE_HOME/juniper/juniper-cascor/logs/`
  (`~/.local/state/...` when unset). `JUNIPER_CASCOR_LOG_DIR` still overrides it. A source checkout keeps
  `<repo>/logs/`.
- **A log file that cannot be written says so.** File logging stays best-effort on any write failure, and now prints
  one notice per process on stderr instead of dropping the file silently.

- **`cascor_constants.constants_api` exports `_PROJECT_API_START_FRESH_REQUIRED_MARKER`, as
  `juniper-cascor/src` has since 2026-09-24.** juniper-cascor#687 added the marker
  (`"[start_fresh_required]"`, the machine-readable prefix on the Start refusal for a staged
  dataset wider than the network) to `src/` only, so `tests/test_drift.py` failed.
  `constants_api/__init__.py` and `constants_api_defaults.py` are re-extracted from `src/`:
  they gain the marker's definition, its import and its two `__all__` entries, and nothing
  else changes.
- **`utils.check_object_pickleability` no longer crashes on Python 3.15.** dill 0.4.1, the
  newest release when re-probed on 2026-11-15, reads `code.co_lnotab`, which Python 3.15
  removed, so `dill.pickles` raised `AttributeError` on any attribute holding a code object,
  such as a lambda, and two tests failed on `ci-cascor-model.yml`'s `Test (Python 3.15)`.
  All three `dill.pickles` calls now pass `safe=True`, so an attribute whose pickling raises
  reads as not pickleable. An input that used to return gives the same answer. The module stays
  drift-identical to `juniper-cascor/src/utils/utils.py`, and
  `test_pickling_error_outside_dills_default_list_reads_false` pins the change on every
  version.

### Security

- **Raised the `torch` floor to `>=2.10.0`** (was `>=2.0`) — the minimal pin that clears
  every *fixable* torch CVE affecting `>=2.0`, up to and including
  [CVE-2025-3001](https://github.com/advisories/GHSA-qfhq-4f3w-5fph) (`lstm_cell` memory
  corruption, fixed in torch 2.10.0). Verified against OSV + GHSA on 2026-06-14. Four torch
  CVEs remain unfixed upstream at every version (CVE-2025-2148, CVE-2025-2149, CVE-2025-2998,
  CVE-2025-3000) and cannot be addressed by any version pin. The deployed `JuniperCascor1`
  runtime already runs torch 2.11.0, which satisfies the new floor.

## [0.1.0] - 2026-06-04

### Added

- **Initial extraction (CW-05 Wave 0).** `juniper-cascor-model` packages the CasCor
  candidate-training core — `candidate_unit/`, `utils/` (utils + activation registry),
  `log_config/`, and candidate-relevant `cascor_constants/` — extracted verbatim from
  `juniper-cascor/src`. Shipped under the same top-level package names cascor uses
  (migration plan §3.1 option (i)) so consumers' imports resolve unchanged. Zero coupling
  to the cascor server/training stack (no FastAPI, `cascade_correlation`, or `api`).
  Enables `juniper-cascor-worker` to execute remote candidates via a single PyPI dependency
  instead of `--cascor-path` + a cascor source mount
  ([juniper-cascor-worker#97](https://github.com/pcalnon/juniper-cascor-worker/issues/97)).
- **Deployment-agnostic logging.** The shared logger now honors `JUNIPER_CASCOR_LOG_DIR`
  for the log-file directory and degrades to console-only (rather than raising) when the
  directory is missing or unwritable — fixes the worker's
  `[Errno 2] '/logs/juniper_cascor.log'` candidate-training crash (CW-05 gap #3). This is
  the one intentional divergence from cascor src (to be backported in Wave 2; tracked by the
  drift-guard allowlist).

### Notes

- Runtime deps: `numpy`, `torch`, `PyYAML`. Optional `[full]` extra (`dill`, `columnar`)
  for the lazily-imported dev/debug helpers in `utils.py`.
