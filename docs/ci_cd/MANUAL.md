# CI/CD Manual

**Project**: Juniper Cascor  
**Version**: 0.3.25  
**Reference**: CASCOR-P1-007

---

## Pipeline Architecture

### Workflow File Location

```
.github/workflows/ci.yml
```

### Trigger Events

| Event           | Branches                                  |
| --------------- | ----------------------------------------- |
| `push`          | `main`, `develop`, `feature/**`, `fix/**` |
| `pull_request`  | `main`, `develop`                         |

### Job Dependency Graph

```
┌────────┐     ┌────────┐
│  lint  │     │  test  │
└────┬───┘     └────┬───┘
     │              │
     │              ├──────────────┐
     │              │              │
     │              ▼              │
     │       ┌─────────────┐       │
     │       │ integration │       │
     │       │  (PR only)  │       │
     │       └─────────────┘       │
     │              │              │
     ▼              ▼              │
┌──────────────────────────────────┘
│
▼
┌──────────────┐
│ quality-gate │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│    notify    │
└──────────────┘
```

---

## Job Details

### Lint Job

**Name**: Code Quality Checks  
**Runs on**: `ubuntu-latest`  
**Python**: 3.14

| Tool    | Purpose           | Continue on Error |
| ------- | ----------------- | ----------------- |
| Black   | Format check      | Yes               |
| isort   | Import sort check | Yes               |
| Flake8  | Linting           | Yes               |
| MyPy    | Type checking     | Yes               |

**Flake8 Configuration**:

- Max line length: 512
- Max complexity: 15
- Ignored: E203, E266, E501, W503
- Exit zero (warnings only)

### Test Job

**Name**: Test Suite  
**Runs on**: `ubuntu-latest`  
**Python Matrix**: 3.14  
**Conda Environment**: JuniperCascor

| Setting             | Value                           |
| ------------------- | ------------------------------- |
| Timeout per test    | 60 seconds                      |
| Test markers        | `unit and not slow`             |
| Max failures        | 10                              |
| Coverage modules    | `cascade_correlation`, `candidate_unit` |

**Steps**:

1. Checkout code
2. Set up Conda environment
3. Install test dependencies (`pytest`, `pytest-cov`, `pytest-timeout`, `pytest-xdist`)
4. Verify test files and create directories
5. Run unit tests (fast only)
6. Upload coverage report
7. Upload test results
8. Check coverage thresholds
9. Generate test summary

### Integration Job

**Name**: Integration Tests  
**Runs on**: `ubuntu-latest`  
**Depends on**: `test`  
**Condition**: Pull request only (`github.event_name == 'pull_request'`)

| Setting          | Value                        |
| ---------------- | ---------------------------- |
| Timeout per test | 120 seconds                  |
| Test markers     | `integration and not slow`   |
| Max failures     | 5                            |

### Quality Gate

**Name**: Quality Gate  
**Depends on**: `lint`, `test`  
**Runs**: Always (`if: always()`)

**Enforcement Rules**:

| Condition      | Result                              |
| -------------- | ----------------------------------- |
| Test failure   | **FAIL** - Exit 1                   |
| Lint failure   | **WARN** - Pipeline continues       |
| Both pass      | **PASS** - Quality gate passed      |

### Notify Job

**Name**: Notification  
**Depends on**: `quality-gate`  
**Runs**: Always

Outputs build status including workflow name, branch, commit SHA, and actor.

---

## Coverage Handling

### Coverage Report Generation

Coverage is generated during the test job:

```bash
python -m pytest \
  -m "unit and not slow" \
  src/tests/unit \
  --verbose \
  --timeout=60 \
  --maxfail=5 \
  --cov=src \
  --cov-report=term-missing \
  --cov-report=xml:reports/coverage.xml \
  --cov-report=html:reports/htmlcov
```

**Output Formats**:

| Format        | Location                          |
| ------------- | --------------------------------- |
| Terminal      | Console output with missing lines |
| XML (Cobertura) | `src/tests/reports/coverage.xml`  |
| HTML          | `src/tests/reports/htmlcov/`      |

### Artifact Upload

| Artifact                 | Retention   | Contents                         |
| ------------------------ | ----------- | -------------------------------- |
| `coverage-report-{ver}`  | 30 days     | `coverage.xml`, `htmlcov/`       |
| `test-results-{ver}`     | 30 days     | `junit.xml`                      |

Artifacts are uploaded via `actions/upload-artifact@v4` and are available even if tests fail (`if: always()`).

### Coverage Threshold

**Threshold**: 80% aggregate (hard fail)  
**Reference**: P2-NEW-002

```bash
python -m coverage report --fail-under="${COVERAGE_FAIL_UNDER:-80}"
```

- If aggregate coverage falls below the threshold, the unit-tests job fails.
- Per-file >=90% and pooled sub-module >=95% statement bars are measured during the rollout with `juniper-coverage-gap-map`; the blocking `--enforce` step lands after all modules clear.
- Increase `COVERAGE_FAIL_UNDER` deliberately as aggregate coverage improves.

---

## Slow Test Handling

### Why Slow Tests Are Excluded

Slow tests (marked with `@pytest.mark.slow`) involve full neural network training cycles that can take 2-5+ minutes per test. Including them in the default CI run would:

- Exceed the 60-second timeout
- Significantly increase pipeline duration
- Risk GitHub Actions timeout limits

### Test Marker Exclusion

Both unit and integration test runs exclude slow tests:

```bash
# Unit tests
-m "unit and not slow"

# Integration tests
-m "integration and not slow"
```

### Running Slow Tests Separately

**Locally**:

```bash
cd src/tests

# Run only slow tests
python -m pytest -m "slow" --timeout=300 -v

# Run all tests including slow
python -m pytest --timeout=300 -v
```

**Using the test runner script**:

```bash
cd src/tests && bash scripts/run_tests.bash -m "slow"
```

### CASCOR-TIMEOUT-001 Resolution

The exclusion of slow tests is documented inline with reference `CASCOR-TIMEOUT-001`. Slow tests require:

- Extended timeout (300 seconds per test)
- Dedicated test runs outside the main CI pipeline
- Manual or scheduled execution for full coverage

---

## Modifying the Pipeline

### Adding New Jobs

1. Define the job in `.github/workflows/ci.yml`:

```yaml
new-job:
  name: New Job Name
  runs-on: ubuntu-latest
  needs: [test]  # Optional dependencies

  steps:
    - name: Checkout Code
      uses: actions/checkout@v6

    - name: Your Step
      run: |
        echo "Running new job..."
```

2. Add to `quality-gate` needs if it should block merges:

```yaml
quality-gate:
  needs: [lint, test, new-job]
```

### Changing Test Markers

Modify the `-m` flag in the pytest command:

```yaml
# Current (fast tests only)
-m "unit and not slow"

# Include slow tests
-m "unit"

# Run specific category
-m "unit and correlation"

# Exclude multiple markers
-m "unit and not slow and not gpu"
```

**Available markers** (the `markers` list in the repo-root `pyproject.toml`'s `[tool.pytest.ini_options]`):

- `unit`, `integration`, `performance`, `slow`, `long`
- `gpu`, `multiprocessing`, `spiral`
- `correlation`, `network_growth`, `candidate_training`
- `validation`, `accuracy`, `early_stopping`
- `requires_juniper_data`, `critical`, `golden`, `conformance`

### Adjusting Timeouts

**Per-test timeout** (in pytest command):

```yaml
# Unit tests: 60s → 120s
--timeout=120

# Integration tests: 120s → 300s
--timeout=300
```

**GitHub Actions job timeout** (add to job definition):

```yaml
test:
  name: Test Suite
  runs-on: ubuntu-latest
  timeout-minutes: 30  # Default is 360 minutes
```

### Adjusting Coverage Thresholds

**Increase the aggregate threshold** in `.github/workflows/ci.yml`:

```yaml
env:
  COVERAGE_FAIL_UNDER: "85"
```

The gate is already strict. Reproduce the same sequence locally from the repository root:

```bash
bash util/run_coverage.bash
```

**Add branch coverage requirement**:

```yaml
python -m pytest src/tests/unit \
  -m "unit and not slow" \
  --cov=src \
  --cov-branch \
  --cov-report=term-missing
```

---

## Lockfile Update Workflow

**Workflow:** `.github/workflows/lockfile-update.yml`  
**Enforcement:** `lockfile-check` / "Lockfile Freshness" in `ci.yml` (required by the quality gate)

### Intent

Keep `requirements.lock` and the derived image lock `requirements-cpu.lock` aligned with `pyproject.toml` when Dependabot or a human bumps dependency ranges. The regen commit uses `CROSS_REPO_DISPATCH_TOKEN` through `createCommitOnBranch` (GitHub-signed, and the push re-triggers CI). `GITHUB_TOKEN` would not re-trigger CI.

### When it runs

1. **Push** to `dependabot/pip/**` by `dependabot[bot]`
2. **Pull request** that changes `pyproject.toml` on a branch in this repository (forks skipped — they cannot push with the PAT)

### PAT availability gate

Secrets are not readable in job `if:` expressions, so the first step exports `HAVE_PAT` from `secrets.CROSS_REPO_DISPATCH_TOKEN != ''` and branches in shell:

| Actor / secret | Outcome |
|----------------|---------|
| PAT present | Checkout with PAT → fresh compile of `requirements.lock` → derive `requirements-cpu.lock` → one signed commit if either file is dirty |
| Dependabot + empty PAT | `::notice::` + skip remaining steps (exit 0) |
| Anyone else + empty PAT | `::error::` + exit 1 |

**Why Dependabot sees an empty PAT:** Dependabot-triggered workflow runs use the Dependabot secret store. Registering the token only under Actions secrets leaves Dependabot runs empty (historical hard-fail on run 30346680261 / #426; fixed by #428). Optional: duplicate the PAT under Dependabot secrets to restore auto-regen.

### Operator recovery when auto-regen no-ops

Regenerate **both** locks with the recipe in [Regenerating both locks](../../notes/DEPENDENCY_UPDATE_WORKFLOW.md#regenerating-both-locks). Commit `requirements.lock` and `requirements-cpu.lock` together. The workflow message is `[dependabot skip] Update requirements.lock and requirements-cpu.lock`.

The freshness error text gives the GPU half of that recipe, with the Dockerfile's torch filled in, and says to re-derive the image lock with the recipe in its header. Both the regen and the freshness gate resolve at the Dockerfile's `ARG TORCH_VERSION` (`--constraint tmp/torch-constraint`, since 2026-11-30, a port of juniper-cascor-worker#240), so the gate fails a GPU lock that holds another torch's CUDA stack. Before that both resolved torch unpinned: [#744](https://github.com/pcalnon/juniper-cascor/pull/744)'s regen gave `requirements.lock` torch 2.15.0's stack under `ARG TORCH_VERSION=2.14.0`, and the gate passed it. The CPU check in the same job only requires dependency names to be present, so version skew between the two locks stays green.

A conf-file `torch` bump (Dependabot's `python-minor` group writes `conf/requirements*.txt`) leaves the image on `ARG TORCH_VERSION`. [#701](https://github.com/pcalnon/juniper-cascor/pull/701) moved those conf lines to `torch==2.14.1` while the Dockerfile and the CPU lock header stayed at `2.14.0`. The same skip commit moved `filelock` to `4.0.11` and `websockets` to `17.2` in both locks after Dependabot had written `filelock==4.0.9` and left `websockets==17.1` in the conf freezes.

Sign the recovery commit. An unsigned commit on the branch blocks merge; squash does not remove it.

> Narrative + troubleshooting matrix: [notes/DEPENDENCY_UPDATE_WORKFLOW.md](../../notes/DEPENDENCY_UPDATE_WORKFLOW.md)

---

## CodeQL Analysis

**Workflow:** `.github/workflows/codeql.yml`  
**Enforcement:** **Required.** The `main` ruleset (`juniper-cascor-rules`, id `15081045`) requires the `Analyze (python)` context, and its `code_scanning` rule also blocks a merge on a CodeQL alert at `error` or a security alert at `high` or above. Findings land in the repository **Security → Code scanning** tab. The workflow is standalone, so it is not in `ci.yml`'s Quality Gate `needs:`. Check the live ruleset rather than this page: `gh api repos/pcalnon/juniper-cascor/rules/branches/main`.

### Intent

Run GitHub CodeQL semantic SAST on the Python tree so query-pack findings (security **and** quality: `queries: +security-and-quality`) sit beside Bandit/Gitleaks/pip-audit rather than replacing them. The workflow file is the fleet Python template; its header names `juniper-data/.github/workflows/codeql.yml` as the copy origin. First-run comment in the YAML: treat the initial cycle as a shakedown, then an owner may promote it to a required context — this repo **has** done that (see **Enforcement** above).

`.github/codeql/codeql-config.yml` (the workflow's `config-file`) leaves the two `cascor_constants/` trees, `src/cascor_constants/` and `juniper-cascor-model/cascor_constants/`, out of the analysis. They hold constant definitions and the imports that chain them between modules, which CodeQL reports as unused globals and unused imports: false positives only, and the file's header says why. Everything outside them keeps the full suite.

### When it runs

| Event | Filter |
|-------|--------|
| `push` | `main`, `develop` |
| `pull_request` | `main` **only** |
| `schedule` | Monday 06:00 UTC (`0 6 * * 1`) — same cron as `security-scan.yml` |

There is **no** `workflow_dispatch`. To force a run: push to `main`/`develop`, open or synchronize a PR targeting `main`, or wait for the weekly cron.

### What it does

1. Checkout (SHA-pinned `actions/checkout`)
2. `github/codeql-action/init` with `languages: python` and `queries: +security-and-quality`
3. `github/codeql-action/autobuild` (Python has no compile step; this is the template default)
4. `github/codeql-action/analyze` with `category: /language:python`

Job `analyze` uses `fail-fast: false` and `security-events: write`. Results do not feed `ci.yml`'s Quality Gate.

### Pins and Dependabot

Dependabot's `github-actions` ecosystem groups `github/codeql-action*` (`.github/dependabot.yml`). One PR bumps all four uses together:

- `codeql.yml`: `init`, `autobuild`, `analyze`
- `ci.yml` Security Scans: `upload-sarif` for Bandit (`reports/security/bandit.sarif`)

Keep those four SHAs aligned. Do not pin a patch version in docs — the group PR updates the SHA and the `# vX.Y.Z` comment.

The Bandit upload runs with `if: always()` and `continue-on-error: ${{ github.event_name != 'pull_request' }}`. On a push or a dispatch it is **best-effort**: a failed SARIF upload does not fail Security Scans. On a PR a failed upload fails Security Scans, with the cause in the upload step's log, because the required `Bandit` context is the check run code scanning creates from that upload: without it the PR would wait forever for a context that never posts. The separate Bandit invocation with `--confidence-level medium --severity-level medium` is the blocking check on findings.

### Contrast

| Workflow | Gitleaks | Bandit | pip-audit | CodeQL |
|----------|----------|--------|-----------|--------|
| `ci.yml` `security` | Yes (skipped on `repository_dispatch`) | Blocking medium+ + SARIF upload | `--strict` + documented torch `--ignore-vuln` list | No (only `upload-sarif`) |
| `security-scan.yml` | No | Blocking medium+ (artifact only) | `--strict` (no ignore list in this workflow) | No |
| `codeql.yml` | No | No | No | Yes |

### Operator pitfalls

- A PR whose base is `develop` never starts CodeQL. Retarget at `main` or push the commits onto `develop`/`main`.
- Monday 06:00 UTC also starts `security-scan.yml`. Overlapping Bandit + CodeQL load is expected, not a stuck runner.
- `security-scan.yml` can be dispatched by hand; CodeQL cannot. Do not look for a "Run workflow" button on **CodeQL Analysis**.
- Monday `pip-audit --strict` in `security-scan.yml` has **no** torch `--ignore-vuln` list. A red scheduled scan can be an advisory `ci.yml` already ignores — compare the two commands before treating it as a new CVE.

> Contract tables: [CI Reference — CodeQL Analysis](REFERENCE.md#codeql-analysis)

---

## Claude Code Workflow

**Workflow:** `.github/workflows/claude.yml`  
**Enforcement:** Not a required status check. It never runs on `push` or `pull_request`, and it does not feed the Quality Gate.

### Intent

Let a person with write access summon the Claude Code assistant by writing `@claude` on an issue, a pull-request comment, or a submitted review. The workflow file is the fleet template. Its header names `juniper-ml/.github/workflows/claude.yml` as the copy origin and says the required secret `ANTHROPIC_API_KEY` is set at org level — confirm this repo can read that secret before relying on the job.

### When it runs

| Event | Types | Text that must contain `@claude` |
|-------|-------|-----------------------------------|
| `issue_comment` | `created` | Comment body |
| `pull_request_review_comment` | `created` | Comment body |
| `pull_request_review` | `submitted` | Review body |
| `issues` | `opened`, `assigned` | Issue body or title |

The `if` uses GitHub's `contains()`, which is a **case-insensitive substring** test. `@Claude` starts the job, and the action matches it like `@claude`. `@claudette` starts the job too.

There is no `workflow_dispatch`. Editing a comment or a review does not schedule a new run. A pull request title or body never schedules a run, because `pull_request` is absent from `on:`. Labeling an issue `claude` never schedules a run, because `labeled` is absent from `on:`.

### What it does

1. Checkout with SHA-pinned `actions/checkout` and `fetch-depth: 1`.
2. Run `anthropics/claude-code-action` with one input: `anthropic_api_key: ${{ secrets.ANTHROPIC_API_KEY }}`.

Job permissions: `contents: write`, `pull-requests: write`, `issues: write`, `id-token: write`, `actions: read`. No other action inputs are set, so trigger phrase, assignee trigger, allowed bots, and branch template stay at the action defaults (`@claude`, unset, empty, empty). `id-token: write` is used on every run that starts: no `github_token` input is passed, so the action trades the job's OIDC token for a Claude GitHub App installation token, and that token makes the GitHub API calls and the pushes. The model itself authenticates with the API key.

### Second gate

Starting the job is the first gate. The action then runs these steps, in this order:

1. **GitHub App token.** The OIDC exchange runs before any check. It fails red when the Claude GitHub App is not installed on the repo or `id-token: write` is missing. A workflow-validation rejection (expected while the workflow file itself is being changed) logs `Skipping action due to workflow validation:` and exits green.
2. **Write permission** must be `admin` or `write`. Otherwise the step throws `Actor does not have write permissions to the repository`. A login ending in `[bot]` passes this check without a lookup.
3. **Bounded phrase.** The action match is case-insensitive and requires whitespace (or the start of the text) before `@claude`, and whitespace, one of `.,!?;:`, or the end of the text after it. A miss logs `No trigger found, skipping remaining steps` and returns success. The job stays green.
4. **Human actor**, only after the phrase matches. `allowed_bots` is empty, so a non-User throws `Workflow initiated by non-human actor:`.

`issues: assigned` is the sharp edge. The workflow `if` reads the issue title and body for every `issues` event, including `assigned`. The action scans that title and body only when the action is `opened`, and `assignee_trigger` is unset. Assigning an issue whose body already contains `@claude` starts a job that skips green (red, at the write check, when the assigner lacks write access).

### Where commits land

On an open pull request the action checks out the PR head branch. Because the workflow checkout is shallow, that fetch uses depth `max(commit count, 20)`. On a same-repo PR Claude pushes to that head. A fork PR is fetched from `refs/pull/<number>/head`, but pushes go only to `origin` (this repo), so they land on a same-named branch here and never update the fork's PR.

On an issue, or on a closed or merged pull request, it creates a local branch from the default branch, which reaches GitHub only if Claude pushes a commit:

```text
claude/issue-<number>-<YYYYMMDD-HHmm>
claude/pr-<number>-<YYYYMMDD-HHmm>
```

The timestamp comes from the runner's local clock (the action uses local `Date` getters, not UTC ones). The name is lowercased and cut at 50 characters.

### Pins and the API key

Record the action version only as the `# vX.Y.Z` comment on the `uses:` line. Dependabot's `github-actions` group is `github/codeql-action*` only, so this action (and this file's checkout pin) each get their own pull request. The second gate lives in the action's source, not in this repo, so any SHA bump can change it (defaults, matcher, check order, messages, branch naming), even when `on:`, the job `if`, `permissions`, and `with:` stay the same. Re-check those at the new SHA before relying on this runbook. This text was verified at `v1.0.240`; `v1.0.237` behaves the same.

`ANTHROPIC_API_KEY` is validated only after a phrase match. A real trigger with a blank secret throws `Environment variable validation failed:` and names `ANTHROPIC_API_KEY` (or `CLAUDE_CODE_OAUTH_TOKEN`, or workload-identity federation). A phrase miss never reaches that check.

### Operator pitfalls

- `@claudette`, `foo@claude`, and `@claude)` start a job that, for an actor with write access, stays green and logs `No trigger found, skipping remaining steps`. Anyone else's run fails at the write check first.
- Case does not matter anywhere: `@Claude` starts the job and runs like `@claude`.
- A login ending in `[bot]` passes the write check without a lookup. With a bounded `@claude` it then fails the human check (`Workflow initiated by non-human actor:`, because `allowed_bots` is empty); without one it skips green. An app account whose login lacks the `[bot]` suffix fails the write check.
- There is no **Run workflow** button on **Claude Code**.

> Contract tables: [CI Reference — Claude Code Workflow](REFERENCE.md#claude-code-workflow)

---

## Environment Setup

### Conda Environment

The pipeline uses Mamba for faster environment setup:

```yaml
- name: Set up Conda
  uses: conda-incubator/setup-miniconda@v3
  with:
    python-version: ${{ matrix.python-version }}
    channels: conda-forge,pytorch,nvidia
    miniforge-version: latest
    use-mamba: true
    activate-environment: JuniperCascor
    environment-file: conf/conda_environment.yaml
```

### Required Directories

The pipeline creates these directories before running tests:

```bash
mkdir -p logs src/logs reports/junit src/tests/reports
```

---

## WS-6 Gates (Golden + Conformance)

### Intent

Before (and during) the WS-6 refactor that repoints cascor onto
`juniper-service-core` / `juniper-model-core`, two **serial** CI lanes freeze
observable behavior and the GrowableModel interface contract. A refactor that
cannot keep both green without an intentional, reviewed golden update fails the
WS-6 kill-criterion.

| Half | Workflow | Roadmap | What it freezes |
|------|----------|---------|-----------------|
| OUT-12 | `golden-regression.yml` | Golden / snapshot regression | Training trajectory, predict-after-load, scrubbed API response shapes |
| OUT-13 | `conformance.yml` | model-core conformance | Shapes / keys / event order via `juniper_model_core.conformance.GrowableModelConformance` |

### Determinism contract (both lanes)

Mirrored in the workflow YAML job `env:` and required for local reproduction:

| Constraint | Value | Why |
|------------|-------|-----|
| Parallelism | **Serial only** — never `-n` / pytest-xdist | Parallel candidate reduction is not bit-stable |
| `CASCOR_NUM_PROCESSES` | `1` | Forces sequential candidate path |
| BLAS threads | `OMP` / `MKL` / `OPENBLAS` / `VECLIB` / `NUMEXPR` = `1` | Set at job level **before** Python loads native libs |
| Python / torch | **3.13** / **2.11.0** (CPU wheel) | Calibration environment; CPU kernels match `+cu` of the same torch version for these tensors |
| Interpreter | GIL required | `conftest` aborts under `Py_GIL_DISABLED` |
| Collection gates | `--golden` or `--conformance` **plus** `--slow --integration` | Markers alone are insufficient — opt-in flags prevent leakage into unit / integration / scheduled-slow |

Unlike goldens, conformance asserts **interface** (shapes / keys / event order),
not float values — so it carries no cross-build tolerance risk. Goldens use
tolerance for floats and exact compare for discrete/structural signals
(`src/tests/golden_support.py`; see `src/tests/fixtures/golden/README.md`).

### CI shape

```
push/PR/workflow_dispatch
        │
        ├─► golden-regression.yml
        │     pip install torch==2.11.0 (CPU) then -e ".[all]"
        │     pytest -m golden --golden --slow --integration src/tests/integration
        │     artifact: golden-regression-results (JUnit, 30d)
        │
        └─► conformance.yml
              pip install torch==2.11.0 (CPU) then -e ".[all]"
              pytest -m conformance --conformance --slow --integration src/tests/conformance
              artifact: conformance-results (JUnit, 30d)
```

Concurrency groups: `golden-${{ github.ref }}` / `conformance-${{ github.ref }}`
with `cancel-in-progress: true`. Permissions: `contents: read` only.

### Operator constraints

1. **Do not add xdist** to either workflow. Serial is the safety property.
2. **Do not drop the opt-in flags.** Without `--golden` / `--conformance`,
   `pytest_collection_modifyitems` skips those markers even when `--slow` and
   `--integration` are present (`src/tests/conftest.py`).
3. **Pin torch before editable install** so `pip install -e ".[all]"` does not
   upgrade away from `2.11.0`.
4. **Regenerate goldens only after intentional behavior change** — set
   `GOLDEN_CAPTURE=1`, review the diff, then re-run without capture. See
   `src/tests/fixtures/golden/README.md`.
5. Conformance skips the kit's bit-exact serialization check (D-C4); predict-
   after-load coverage stays in the golden lane at `allclose` tolerance.

### Package path-filtered CI

| Workflow | Working directory | Matrix | Notes |
|----------|-------------------|--------|-------|
| `ci-protocol.yml` | `juniper-cascor-protocol/` | Python 3.12, 3.13; 3.15 informational (never blocks) | 95% package coverage + `juniper-coverage-gap-map --enforce`; then build/`twine check` |
| `ci-cascor-model.yml` | `juniper-cascor-model/` | Python 3.12; 3.15 informational (never blocks) | CPU torch + `[test,full]`; coverage includes drift-guard; per-file gate via `juniper-ci-tools`. Runs on every PR: a `changes` job skips the package jobs when the PR touches neither the package, the `src/` trees it is extracted from, nor the workflow, and `Model required checks` (required in ruleset 15081045) reports either way |

Both trigger on `paths:` for their package tree (and their workflow file) plus
`workflow_dispatch`. They do **not** replace server `ci.yml`.

The Python 3.15 legs are informational (phase 1 of the Python 3.15 migration):
each `test` job's `include` entry sets `experimental: true`, and the job-level
`continue-on-error: ${{ matrix.experimental == true }}` lets that leg fail
without failing the job or skipping `build`.

## PyPI Publishing

### Intent

Release packages from this monorepo via Trusted Publishing (OIDC) — no long-lived PyPI API tokens in GitHub secrets. Each package has its own workflow so a sub-package cut does not republish the main app (and vice versa).

### Workflows and Tag Guards

| Workflow | Package / working dir | Runs when release tag… | Manual re-fire |
|----------|----------------------|------------------------|----------------|
| `publish.yml` | `juniper-cascor` (repo root) | `startsWith(..., 'v')` — e.g. `v0.7.0` | Republish only (`workflow_dispatch` from the tag with `republish_from_testpypi`) |
| `publish-protocol.yml` | `juniper-cascor-protocol/` | `juniper-cascor-protocol-v*` | Yes (`workflow_dispatch` from the tag: a full re-fire, or `republish_from_testpypi`) |
| `publish-cascor-model.yml` | `juniper-cascor-model/` | `juniper-cascor-model-v*` | Yes (`workflow_dispatch` from the tag: a full re-fire, or `republish_from_testpypi`) |

All three listen to `release: types: [published]`. A single Release fires every workflow file; the `if:` tag-prefix guards skip jobs that are not for that package. Sub-package workflows also set `concurrency.group: publish-<pkg>-${{ github.ref_name }}` with `cancel-in-progress: false` so a manual dispatch cannot race a live release onto immutable TestPyPI.

### Pipeline Shape

```
Release published (matching tag)
        │
        ▼
   Build and Validate: build + twine check, ONCE (a re-run reuses it)
   SHA256SUMS recorded; dist + SHA256SUMS uploaded as ONE artifact
        │
        ▼
   Publish to TestPyPI  (environment: testpypi, id-token: write)
   download → check against SHA256SUMS → upload
        │
        ▼
   TestPyPI's JSON must list exactly those files and sha256
        │
        ▼
   Verify the TestPyPI install  (its own job: contents: read, no environment, no id-token)
   install from TestPyPI ONLY, outside any checkout
   (--no-deps, --index-url https://test.pypi.org/simple/)
        │
        ▼
   Publish to PyPI      (environment: pypi, id-token: write, needs: both TestPyPI jobs)
   download → check against SHA256SUMS → TestPyPI's JSON again → upload
        │
        ▼
   PyPI's JSON must list exactly those files and sha256
```

**Anti-target-squatting verify** (release-train Phase 0.2 / juniper-ml#384): never add `--extra-index-url https://pypi.org/simple/` to the TestPyPI install step. Under `--no-deps`, a pypi.org fallback could only resolve a squatted same-name *target* package. The main package and `juniper-cascor-model` assert via a torch-free `__version__` import; `juniper-cascor-protocol` asserts via `importlib.metadata` because importing the package pulls the numpy BinaryFrame codec (absent under `--no-deps`), and finds the package with `importlib.util.find_spec`, which locates it without running it: the metadata alone would pass a wheel that lacks the package.

**The install check runs in a job of its own**, `Verify the TestPyPI install` (ruling 2 of 2026-11-16). It needs `Publish to TestPyPI`, and `Publish to PyPI` needs both. It runs the package TestPyPI serves, so it holds `contents: read` and nothing else, with no environment and no `id-token`: nothing it runs can mint a credential, and the job that can, `Publish to TestPyPI`, runs only the template steps and the upload. It installs and imports from `$RUNNER_TEMP`, outside any checkout: `python -c` puts its working directory first on `sys.path`, and this repository's root holds `juniper_cascor/`, so an import run in a checkout could pass without the wheel. A sub-package's job reads its version from a sparse checkout that keeps no credential (`persist-credentials: false`), and `publish.yml`'s reads the release's tag through the step's `env`, never pasted into the script. Each install check makes 5 tries, 10 s apart (`publish.yml` waits 30 s first), because TestPyPI's simple index can lag behind its JSON. After the fifth failed try it stops with `… is not installable from TestPyPI after 5 tries (index lag?): Re-run failed jobs; a real failure repeats`, rather than fall through to an import that fails as if the package were broken. Its name holds `TestPyPI`, so juniper-ml's release-train ceremony reads its failure as `HALT_TESTPYPI`. The ceremony's monitor gives a run 900 s (`DEFAULT_MONITOR_TIMEOUT_SECONDS`) to reach the `pypi` gate, and the new job adds one job start to that path.

### One Artifact, Checked Against TestPyPI

**Intent:** PyPI receives exactly the files TestPyPI took, whose wheel the install check installed, and the run proves it. Until 2026-11-15 `publish.yml` ran `python -m build` in each publish job, so PyPI served a second build of every release: the 0.13.0 wheel is `eda26e26…` on PyPI and `f5dbc1b6…` on TestPyPI, and the 0.14.0 wheel `b70f3d39…` against `c5c9a5dc…` (their sdists differ too). Each job also ran an unpinned `pip install build twine`, so a long `pypi` gate could change the build backend between the two builds.

Now the `build` job writes the sdist and wheel once, records their sha256 in `SHA256SUMS`, and uploads both as one artifact; on a re-run attempt it reuses that artifact instead of building again. Each publish job downloads it and checks the files against `SHA256SUMS` before it uploads them. After the TestPyPI upload, TestPyPI's JSON for the version must list exactly those files with those sha256. The PyPI job checks TestPyPI's JSON again before its own upload, and PyPI's after it. An index never takes a second file under a name it already holds, so TestPyPI's record cannot change once the TestPyPI job has run: it witnesses the files the PyPI job uploads, whose wheel the install check installed. Only the jobs that upload hold `id-token: write`, so neither the build nor the install check can mint a credential. The step-by-step contract is in [`REFERENCE.md` § One-Artifact Contract](REFERENCE.md#one-artifact-contract).

**Copying the template into another publish workflow.** The steps marked `One-artifact publish template`, and the whole `republish` job, read nothing but the workflow `env` values `PUBLISH_PACKAGE` (the distribution's name on the index), `PUBLISH_DIST_DIR` (where the build writes, relative to the workspace) and `PUBLISH_TAG_PREFIX` (what the package's release tags start with: `v` in a single-package publisher, `<package>-v` in a sub-package one; the build job's tag guard names the same prefix, since a job-level `if:` cannot read `env`), each JSON check's `INDEX_URL`, and the runner's own variables. Copy them verbatim, set the three values, and point every upload's `packages-dir` at `${{ env.PUBLISH_DIST_DIR }}/`. Keep the order:

1. first in the build job, `Reuse an earlier attempt's artifact`, and `if: steps.reuse.outputs.reuse != 'true'` on every later step of that job;
2. after the build: `Record SHA256SUMS`, then `Upload dist artifacts`;
3. in each publish job: `Download dist artifacts`, then `Verify the dist against SHA256SUMS`, before the upload;
4. TestPyPI's JSON after the TestPyPI upload, as that job's last step, and again before the PyPI upload;
5. the install check in a job of its own, `Verify the TestPyPI install`, which needs the TestPyPI job, holds `contents: read` alone, and installs and imports from `$RUNNER_TEMP`; the PyPI job needs both;
6. PyPI's JSON after the PyPI upload;
7. the `republish` job and the `workflow_dispatch` input `republish_from_testpypi`, in the same workflow file: PyPI's trusted publisher names that file and the `pypi` environment.

Give the workflow `permissions: {}` (or `contents: read`) and each job its own, which replace the workflow's rather than add to them: the build `contents: read` and `actions: read`; the TestPyPI job and the PyPI job `id-token: write` alone, since neither checks anything out; the install check `contents: read` alone; the republish job `actions: read` and `id-token: write`. If the build job already runs on a dispatch, exclude the republish dispatch from its `if:`, and admit a plain dispatch only from the package's own tag (`startsWith(github.ref_name, '<prefix>')`), as the sub-package publishers do. A checkout empties the workspace, so none may run between a job's download and its last template step. Never set `skip-existing` (nor the action's older `skip_existing`) on the TestPyPI upload: an earlier file under the same name would be kept silently, and the install check would test that file. Nor `attestations: false`; and no `continue-on-error`, `|| true` or `if:` beyond the template's on any check: each switches a check off.

### Recovering a Release That Did Not Reach PyPI

The Overtoad's ladder (ruling of 2026-11-15), in this order. Every rung publishes the files TestPyPI took, or nothing.

1. **Republish TestPyPI's files.** Dispatch the release's own workflow from its tag:

   ```bash
   gh workflow run publish.yml --repo pcalnon/juniper-cascor --ref v<version> -f republish_from_testpypi=true
   # sub-packages: publish-cascor-model.yml --ref juniper-cascor-model-v<version>,
   #               publish-protocol.yml --ref juniper-cascor-protocol-v<version>
   ```

   Only `Republish the tested files (dispatch only)` runs. It waits at the `pypi` gate like the release run (a fresh approval, then the 5-minute timer). Its first step then refuses unless the tag's newest release run of the workflow exists and each of its jobs whose name holds `TestPyPI`, `Publish to TestPyPI` and `Verify the TestPyPI install`, concluded success in its latest attempt (ruling 1 of 2026-11-16). A re-run gives every job a record in the new attempt: one it runs again gets its new result, and one "Re-run failed jobs" carries over gets a copy of its earlier one, so each job counts with its newest result. Then it builds nothing, downloads the version's files from TestPyPI, checks each file's bytes against TestPyPI's JSON and, while the release run's artifact exists (90 days), against its `SHA256SUMS`, uploads them, and checks PyPI's JSON. Once the artifact has expired, TestPyPI's JSON is the only record: the job takes every file TestPyPI lists for the version, each checked against the sha256 listed with it. It needs neither the release run's artifact nor its re-run window: only the run's record and TestPyPI still holding the files.
2. **If that fails, within 30 days of the release run: "Re-run failed jobs"** on the release run. The re-run reuses the run's artifact and waits at the gate again (a fresh approval, then the 5-minute timer). GitHub refuses a re-run after 30 days.
3. **Otherwise, cut a new patch version.**

The usual case is a PyPI job that failed after waiting 30 days for approval, GitHub's cap on a deployment's wait: the run is then past its 30-day re-run window, and rung 1 is the way back. While the artifact exists, `gh run download <run-id> --repo pcalnon/juniper-cascor -n juniper-cascor-dist` fetches the exact files that run built, for inspection.

**When rung 1 refuses, or a release run failed before PyPI:**

- **A TestPyPI job failed on index lag** (a JSON check gave up, or the install check stopped with `… is not installable from TestPyPI after 5 tries (index lag?)`, before TestPyPI served the version): within 30 days, "Re-run failed jobs" on the release run. It runs the failed job and those after it again. A re-run `Publish to TestPyPI` uploads the same bytes, from the run's artifact, which the index accepts (HTTP 200 for a byte-identical file), and repeats its JSON check; the install check then runs again. Once both pass, the PyPI job waits at the gate as usual, and rung 1 has a release run to accept.
- **The install check failed for real** (the package does not install or import, and a re-run fails the same way): cut a new patch version. If unsure, Re-run failed jobs first: index lag passes on a re-run, and a real failure repeats. Neither a re-run nor a same-version re-cut can fix a real failure, because the index refuses new bytes under a file name it already holds.
- **A Release that was re-cut**: never delete a Release and publish it again to retry; use "Re-run failed jobs". A re-cut starts a new release run, which builds again. Once TestPyPI holds the version, it refuses the new run's files (HTTP 400: it holds those file names), and that failed run is then the tag's newest, so rung 1 refuses the tag for good, and the next rung applies: "Re-run failed jobs" on the original release run, within 30 days of it; then rung 3.
- **A sub-package version that a plain `workflow_dispatch` re-fire published**: no release run of its tag passed its TestPyPI jobs, so rung 1 refuses it. Rung 2, "Re-run failed jobs", applies to that dispatch run, within 30 days of it; then rung 3.
- **A tag that is not `PUBLISH_TAG_PREFIX` followed by the exact version** (`v<version>` here; `juniper-cascor-model-v<version>` and `juniper-cascor-protocol-v<version>` for the sub-packages): the republish takes the version from the tag, so such a tag cannot be republished, and the job fails without publishing (juniper-data-client's `v0.3.1-beta`, which shipped 0.3.1's files, is one). For tags cut after this change, a sub-package publisher dispatched from a `v<version>` tag publishes nothing: with `republish_from_testpypi` the republish job refuses the tag before any request, and without it the build job's guard skips the run.

Each rung acts on the workflow file as of the tag: a tag cut before juniper-cascor#767 merged (2026-11-15), 0.14.0's included, has no rung 1, and one cut before this change runs rung 1 without the check of the release run's TestPyPI jobs.

**Never "Re-run all jobs"** on a publish run, nor `gh run rerun <id>` without `--failed`: use **Re-run failed jobs**. download-artifact takes the newest artifact of a name, so a re-run build became the file every later job uploaded. juniper-ml's run 38045867684 published a rebuild of juniper-ci-tools 0.9.1 that way: PyPI serves `1dc8e01e…`, TestPyPI `ade363e8…`. The build job's `Reuse an earlier attempt's artifact` step now skips such a rebuild, but a tag cut before it lacks the step.

### Operator Constraints

1. **Publish by cutting a GitHub Release**, not `git push <tag>`. Sub-package workflows intentionally omit `push: tags` — dual triggers double-fired concurrent uploads that raced TestPyPI (juniper-ml#555; 400 "file already exists").
2. **Match the tag prefix** to the package. A `v*` Release skips protocol/model builds; a `juniper-cascor-protocol-v*` Release skips `publish.yml`'s `startsWith('v')` jobs.
3. **OIDC Trusted Publishing** must be configured on both TestPyPI and PyPI for each project (`permissions.id-token: write`; GitHub Environments `testpypi` / `pypi`).
4. **Keep `pypa/gh-action-pypi-publish` SHA-pinned** (trailing `# vX.Y.Z` comment). Dependabot opens bumps across all three workflows together. Prefer staying current: the action bundles Twine/sigstore for the upload step, and older pins have hit short-lived GitHub OIDC token lifetimes (~5 minutes) on large multi-wheel publishes.
5. **Treat Twine as three independent surfaces** (see below). A Dependabot bump of `conf/requirements_ci.txt` does **not** pin the publish jobs' `twine check` or the action's upload Twine.

### Twine Pin Surfaces

| Surface | Where | How Twine is selected | What a Dependabot Twine major bump changes |
|---------|-------|----------------------|---------------------------------------------|
| CI freeze (pip) | `conf/requirements_ci.txt` | Exact pin (currently `twine==7.0.0`) in the generated freeze | Yes — the Dependabot pip ecosystem can open a major bump here |
| CI freeze (conda) | `conf/conda_environment_ci.yaml` | Exact pin under `pip:` (currently `twine==6.2.0`) | Often lags the pip freeze until the next `juniper-generate-dep-docs` commit |
| Publish / package CI `twine check` | `publish.yml`, `publish-protocol.yml`, `publish-cascor-model.yml`, `ci-protocol.yml`, `ci-cascor-model.yml` | Unpinned `pip install build twine` or `pip install --upgrade build twine` at job time | No — those jobs resolve whatever Twine is current on PyPI |
| Upload Twine | `pypa/gh-action-pypi-publish` (SHA-pinned) | Bundled inside the action | No — only an action SHA bump changes the uploader |

**Intent:** keep local/CI metadata validation honest without implying that freezing Twine in `requirements_ci.txt` controls release uploads.

**Twine 7.0.0 operator notes** (verify against the [twine changelog](https://github.com/pypa/twine/blob/main/docs/changelog.rst) before merging a major bump):

- **Metadata 2.0 rejected.** Twine 7 drops the Metadata-Version 2.0 monkeypatch (never an official standard) while fixing Metadata 2.5 uploads. This repo's packages are PEP 621 + setuptools (`pyproject.toml` build backends) and emit modern metadata — still run `python -m build && twine check dist/*` under Twine ≥ 7 before the first post-bump Release.
- **`packaging >= 26.1`.** Twine 7 raises its packaging floor. Prefer a current `packaging` in any environment where you run a local `twine check` (old parsers can also mis-read `license-file`).
- **UTF-8 `.pypirc` reads / richer `--version` / non-standard HTTP status handling.** Relevant for manual uploads and verbose CI logs; Trusted Publishing paths do not use `.pypirc`.

**Review checklist for a `twine` major Dependabot PR:**

1. Confirm the diff is limited to the CI freeze (`conf/requirements_ci.txt`) and any lockfile collateral — Twine is not a runtime `pyproject.toml` dependency.
2. Expect `conf/conda_environment_ci.yaml` to still show the previous pin until the dependency docs are regenerated; do not treat that lag as a publish blocker.
3. Smoke-check metadata under Twine 7 locally (or rely on the next `ci-protocol` / `ci-cascor-model` / publish build job, which already installs current Twine unpinned).
4. Remember that upload Twine still tracks the SHA-pinned `gh-action-pypi-publish` action, not this freeze.

### Re-firing a Failed Sub-Package Publish

```bash
# A full re-fire builds again: only for a failure BEFORE TestPyPI took the version. Always from the release tag.
gh workflow run publish-protocol.yml --repo pcalnon/juniper-cascor --ref juniper-cascor-protocol-vX.Y.Z
# or
gh workflow run publish-cascor-model.yml --repo pcalnon/juniper-cascor --ref juniper-cascor-model-vX.Y.Z
```

Dispatch from the release tag. A dispatch runs the workflow file as of its ref, so for tags cut after this change the build job runs a plain dispatch only from a ref whose name starts with the package's own prefix: one from a `v<version>` tag or another package's tag builds nothing. The guard tests the ref's name, not that it is a tag; both publish environments admit tag refs only, so a dispatch from a branch publishes nothing either. A full re-fire builds new files, so it works only while TestPyPI does not hold the version yet. Once TestPyPI took it, follow [Recovering a Release That Did Not Reach PyPI](#recovering-a-release-that-did-not-reach-pypi), which `-f republish_from_testpypi=true` starts.

`publish.yml` (main package) has a `workflow_dispatch` for the republish job only; a dispatch without the input runs nothing. Otherwise use **Re-run failed jobs** on the release run, never "Re-run all jobs". A new Release is a new run, which TestPyPI refuses for a version it already holds.

---

## Troubleshooting

### Test Timeout Failures

If tests timeout:

1. Check if slow tests are accidentally included
2. Increase `--timeout` value
3. Add `@pytest.mark.slow` to long-running tests

### WS-6 Golden / Conformance Failures

1. Confirm you reproduced with the calibration pins (Python 3.13, torch 2.11.0,
   single-thread BLAS, `CASCOR_NUM_PROCESSES=1`, GIL env) — not the main CI 3.14
   conda lane.
2. Confirm serial execution (no xdist worker count in the command or plugin).
3. For goldens: check whether an intentional behavior change needs
   `GOLDEN_CAPTURE=1` + reviewed fixture update (`src/tests/fixtures/golden/`).
4. For conformance: failures are interface/shape/order — compare against
   `GrowableModelConformance` expectations, not float noise.

### Coverage Report Missing

If coverage artifacts are empty:

1. Verify `--cov` paths are correct relative to test execution directory
2. Check that test files are found (`find src/tests -name "test_*.py"`)
3. Ensure `pytest-cov` is installed

### Conda Environment Failures

If environment setup fails:

1. Verify `conf/conda_environment.yaml` syntax
2. Check channel availability (conda-forge, pytorch, nvidia)
3. Review disk space (pipeline includes cleanup step)

### Lockfile Freshness / Update Lockfile

| Symptom | Cause | Fix |
|---------|-------|-----|
| Lockfile Freshness red; Update Lockfile green with no commit | Dependabot PAT gate no-op | Register `CROSS_REPO_DISPATCH_TOKEN` under Dependabot secrets, or push a local regen |
| Update Lockfile fails on a human `pyproject.toml` PR | Actions PAT missing | Restore Actions secret or commit the lock in the PR |
| Freshness fails after a range bump | Lock cannot satisfy new mins | Regen both locks ([recipe](../../notes/DEPENDENCY_UPDATE_WORKFLOW.md#regenerating-both-locks)) |
| Freshness fails with `does not resolve with torch==X.Y.Z` (`No solution found`) | `requirements.lock` holds another torch's CUDA stack than `ARG TORCH_VERSION`, e.g. after an ARG bump | Regen both locks; the recipe holds torch at the ARG |

### Publish Failures

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| TestPyPI `400 File already exists` on a fresh Release | Dual trigger (`release` + `push: tags`) or concurrent `workflow_dispatch` | Keep a single `release: published` trigger; rely on concurrency groups; bump version for a new upload |
| OIDC / trusted publisher errors | Missing PyPI pending publisher or wrong workflow/env name | Register the workflow + environment on TestPyPI/PyPI; ensure `id-token: write` |
| `Verify the TestPyPI install` fails: `… is not installable from TestPyPI after 5 tries (index lag?)` | TestPyPI's simple index had not caught up after the 5 tries, or the package does not install | Use Re-run failed jobs on the release run: it runs the install job again, then the PyPI job. Index lag passes on a re-run; a real failure repeats, and needs a new patch version |
| `Verify TestPyPI serves exactly these files` fails: TestPyPI lists a file this run did not build, or with another sha256 | TestPyPI already held other files for this version (an earlier run's build), or the artifact is not what the build recorded | The run stopped before the install check and the PyPI upload, and rung 1 refuses the version. Find which upload put the other file there; cut a new patch version |
| `Verify PyPI serves exactly these files` fails: PyPI lists a file this run did not build, or with another sha256 | PyPI already held another file for this version (an earlier upload) | This run's files are already on PyPI: the step runs after the upload, so there is no publish left to stop. Compare PyPI's JSON for the version with TestPyPI's and find which upload put the other file there; only a new patch version ships tested files under a clean version |
| `Verify TestPyPI still serves exactly these files` fails in the PyPI job, before its upload | TestPyPI did not answer within the bound, or its JSON no longer matches the artifact | Nothing reached PyPI. A TestPyPI outage has no override: once TestPyPI answers, use Re-run failed jobs (a fresh approval, then the 5-minute timer). A mismatch means the artifact is not what TestPyPI took: do not publish it |
| A JSON check gives up after 20 attempts | The index never listed the version or a file within the bound: 19 sleeps of 15 s (285 s) plus up to 20 request timeouts of 30 s, about 15 minutes at worst | Re-run failed jobs: the index accepts a re-upload of identical files, and the check runs again. Re-running the PyPI job needs a fresh approval and waits the 5-minute timer again |
| `Verify the dist against SHA256SUMS` fails | The downloaded directory holds a file the build did not record, or misses or alters one | Re-run failed jobs; if it fails again, the artifact is wrong: do not publish it |
| PyPI's files differ from TestPyPI's after a re-run | "Re-run all jobs" (or `gh run rerun <id>` without `--failed`) on a tag cut before the reuse step: the rebuild became the newest `<pkg>-dist` | Use Re-run failed jobs. The reuse step in `Build and Validate` skips such a rebuild |
| The PyPI job failed after waiting 30 days for approval, or `Download dist artifacts` finds no artifact | The gate's 30-day cap passed, which also puts the run past GitHub's 30-day re-run window; or the artifact expired (90 days) | Follow [the recovery ladder](#recovering-a-release-that-did-not-reach-pypi): the republish dispatch copies TestPyPI's files without the artifact |
| `Republish the tested files` fails at `Download TestPyPI's files and verify them` | A file's bytes do not hash to TestPyPI's JSON, the JSON lists a file that is not this package and version, or the release run's `SHA256SUMS` disagrees with TestPyPI | Do not publish TestPyPI's files: within 30 days of the release run, use Re-run failed jobs on it; otherwise cut a new patch version |
| `Republish the tested files` fails at `Find the release run's artifact` | The tag is not `PUBLISH_TAG_PREFIX` and the version; the tag has no release run of this workflow; or a job of that run whose name holds `TestPyPI` did not conclude success in its latest attempt (ruling 1 of 2026-11-16), which is also what a re-cut Release of a version TestPyPI held leaves: a newest run that TestPyPI refused | The job's log names each TestPyPI job and its conclusion. Index lag: within 30 days, Re-run failed jobs on the release run, then rung 1 again if PyPI still lacks the version. A failed install check: Re-run failed jobs first; if it fails again, a new patch version. A re-cut Release: Re-run failed jobs on the original release run, within 30 days of it. A sub-package version a plain dispatch published: Re-run failed jobs on that dispatch run |
| Protocol verify import fails under `--no-deps` | Expecting `import juniper_cascor_protocol` | Use `importlib.metadata` for the version and `importlib.util.find_spec` for the package (the workflow does both) |
| Wrong package published / skipped | Tag prefix mismatch | Use `v*` for the app, `juniper-cascor-<pkg>-v*` for sub-packages |
| `twine check` fails after merging a Twine major in `requirements_ci.txt` | The local/CI freeze Twine is not what publish uses; or the Metadata-Version is too old for Twine 7 | Rebuild with current setuptools; run `twine check` under Twine ≥ 7; do not expect the freeze pin to change the action's upload Twine |
| CodeQL did not run on this PR | `codeql.yml` `pull_request` branches are `[main]` only | Retarget the PR at `main`, or push to `main`/`develop` |
| Cannot click **Run workflow** on CodeQL Analysis | No `workflow_dispatch` on `codeql.yml` | Push / PR-against-`main` / wait for Monday 06:00 UTC |
| `@claude` left a green **Claude Code** run and no reply | Substring `if` matched; the action wanted a bounded `@claude`, or the event was `issues` `assigned` | Use `@claude` as its own word in a new comment, a submitted review, or a newly opened issue |
| **Claude Code** failed: `Actor does not have write permissions to the repository` | Actor is below `write`, or is an app account whose login lacks the `[bot]` suffix | Comment as a user with `admin` or `write` |
| **Claude Code** failed: `Workflow initiated by non-human actor:` | `allowed_bots` is empty | A human has to send the triggering text |
| **Claude Code** failed: `Environment variable validation failed:` mentioning `ANTHROPIC_API_KEY` | Secret missing on a real trigger | Confirm the repo can read `ANTHROPIC_API_KEY` |
| Dependabot CodeQL PR touches `ci.yml` too | `upload-sarif` is in the same `codeql-action` group | Expected — review Bandit SARIF pin with the CodeQL pins |
| Security tab missing Bandit but Security Scans is green (push or dispatch) | `upload-sarif` is `continue-on-error` except on PRs | Check the upload step log; the blocking Bandit CLI still ran |
| Security Scans red on a PR at **Upload Bandit SARIF to GitHub Security** | The upload failed; on a PR that fails the job, since the required `Bandit` context would otherwise never post | Read the upload step log, fix the cause, re-run the job |
| `conda_environment_ci.yaml` still pins old Twine after a `requirements_ci.txt` bump | Generated freezes update on different cadences | Regenerate via the CI dependency-docs job (`juniper-generate-dep-docs`); publish jobs ignore both freezes |

---

## References

- **CASCOR-P1-007**: CI/CD Pipeline Setup
- **CASCOR-TIMEOUT-001**: Slow Test Exclusion
- **P2-NEW-002**: Coverage Thresholds in CI
- **juniper-ml#384 / #555**: TestPyPI verify policy and dual-trigger race
- **JuniperCanopy CI/CD**: Base workflow pattern
- **CodeQL**: `.github/workflows/codeql.yml` (required check `Analyze (python)`)
- **Claude Code assistant**: `.github/workflows/claude.yml` (comment / review / issue `@claude`; not a required check)
