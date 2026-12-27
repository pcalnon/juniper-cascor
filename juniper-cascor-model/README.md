# juniper-cascor-model

Shared **CasCor candidate-training core** for the Juniper ML platform — the importable
model code a distributed CasCor worker needs to execute a candidate unit, decoupled from
the cascor server / training stack.

## Why this exists

`juniper-cascor-worker` executes candidate-training tasks dispatched by `juniper-cascor`.
To do that it must be able to import `CandidateUnit` and its dependencies — but the worker
container historically had **no** cascor codebase, no candidate-training deps, and several
environment mismatches, so every remote candidate crashed on import
(`ModuleNotFoundError: candidate_unit`). See
[juniper-cascor-worker#97 (CW-05)](https://github.com/pcalnon/juniper-cascor-worker/issues/97).

`juniper-cascor-model` is the canonical fix (CW-05 Approach A): a single PyPI package the
worker depends on, instead of needing the cascor source tree on `sys.path`.

## What's inside

Extracted verbatim from `juniper-cascor/src` (zero coupling to the server/training stack —
no FastAPI, no `cascade_correlation`, no `api`):

- `candidate_unit/` — `CandidateUnit` (the trainable candidate node).
- `utils/` — `utils` helpers + `activation` (the full `ActivationWithDerivative.ACTIVATION_MAP`).
- `log_config/` — the shared logger (made deployment-agnostic, see below).
- `cascor_constants/` — candidate-relevant constants.

Per the migration plan these ship under the **same top-level package names** cascor uses,
so the canonical imports resolve verbatim.

## Install

```bash
pip install juniper-cascor-model           # core (numpy, torch, PyYAML)
pip install juniper-cascor-model[full]     # + optional dev/debug helpers (dill, columnar)
```

## Usage

```python
from candidate_unit.candidate_unit import CandidateUnit
from utils.activation import ActivationWithDerivative

assert "Tanh" in ActivationWithDerivative.ACTIVATION_MAP   # 33 activations, both casings
```

## Deployment-agnostic logging

The shared logger prints each record to the console and appends it to a log file.

- **Where the file goes.** Each process writes its own file, `juniper_cascor.<pid>.log`, and only in custom mode;
  12-factor mode (`JUNIPER_CASCOR_LOG_MODE=12factor`, the default under systemd, Kubernetes or a container) writes
  stdout only. An installed copy writes `$XDG_STATE_HOME/juniper/juniper-cascor/logs/juniper_cascor.<pid>.log`
  (`~/.local/state/juniper/juniper-cascor/logs/` when `XDG_STATE_HOME` is unset), never inside the environment or
  site-packages. Set **`JUNIPER_CASCOR_LOG_DIR`** before import to choose the directory; a missing directory is
  created on demand.
- **When it cannot be written** (read-only filesystem, permission, full disk), records still reach the console, one
  notice per process on stderr says so, and training continues.
- **Level.** `JUNIPER_CASCOR_LOG_LEVEL` (legacy `CASCOR_LOG_LEVEL` still honored) sets the level at import;
  `Logger.set_level(...)` and a `CandidateUnit`'s `CandidateUnit__log_level_name` change it at runtime. The level
  is class-wide, so the most recently built unit's level applies to every unit in the process.

## Relationship to juniper-cascor

This package is **extracted from** `juniper-cascor/src` and kept byte-identical to it by a
drift-guard test (every module it ships under `candidate_unit/`, `utils/`, `log_config/` and `cascor_constants/`, the logger included), pending `juniper-cascor` itself adopting
the package (CW-05 plan Wave 2). Until then, cascor remains the upstream source of truth for
the candidate-training code.

## License

MIT — see [LICENSE](LICENSE).
