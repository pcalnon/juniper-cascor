#!/usr/bin/env python3
"""
Project:     Juniper
Sub-Project: juniper-cascor
Application: util
Author:      Paul Calnon
Version:     0.1.0
License:     MIT License

Run any subset of juniper-cascor's tests locally, with the commands CI runs.

Related: ``juniper_ci_tools.run_tests`` in juniper-ci-tools 0.10.1 (the engine this declares a spec for; its canonical
home is juniper-ml's ``juniper-ci-tools/`` tree); the six workflows it reads (``MAIN_WORKFLOWS`` and
``PACKAGE_WORKFLOWS`` below); src/tests/unit/test_run_tests.py (this spec against the real workflows and the docs; the
engine's own suite is juniper-ml's juniper-ci-tools/tests/test_run_tests.py); docs/REFERENCE.md § Running Tests
Locally (the operator documentation).

Why this exists
---------------
CI tests this repository in twelve pytest jobs across six workflows. In ``ci.yml``, ``unit-tests`` runs ``-m "unit and
not slow"`` on ``src/tests/unit`` with coverage, then the coverage floor (``coverage report
--fail-under=${COVERAGE_FAIL_UNDER}``, set in the workflow's ``env:``); ``quick-integration-tests`` and
``integration-tests`` run ``-m "integration and not slow"`` with ``--integration``; ``security`` re-runs
``src/tests/unit/test_gitleaks_pr_scan.py`` with a variable that turns its skip into a failure. ``conformance.yml`` and
``golden-regression.yml`` are the WS-6 gates: serial, single-threaded, on the torch their ``env:`` pins.
``scheduled-tests.yml`` runs the slow, long-running and performance lanes nightly. ``ci-cascor-model.yml`` and
``ci-protocol.yml`` test the two sub-packages in their own directories, each with a per-file coverage gate.
``util/run_coverage.bash`` (``make coverage``) and the ``cd src && python -m pytest ...`` commands in AGENTS.md
reproduce parts of this by hand. This script runs any subset of those jobs as CI runs them, reading the commands from
the workflows on every run, so its lanes cannot drift from CI's.

What is juniper-cascor's own
----------------------------
Everything that runs is the engine's: ``juniper_ci_tools.run_tests`` (the ``--help`` epilog and docs/REFERENCE.md say
how it selects, runs and reports). This file declares only what the engine cannot read from the workflows, as its
``RepoSpec``:

- every pytest job of ``MAIN_WORKFLOWS`` is a lane named by its job id (``unit-tests``; ``unit`` works too, the
  ``-tests`` suffix stripped), and ``PACKAGE_WORKFLOWS`` give one lane each, named by the workflow (``cascor-model``,
  ``protocol``) and grouped as ``packages``. The two lists are explicit because both package workflows name their job
  ``test``: read by job id they would be two lanes named ``test``, a usage error. A workflow that starts running
  pytest must join one of them, which src/tests/unit/test_run_tests.py checks. The ``python3 -m unittest`` steps of
  the pull-request workflows would form the ``unittest`` lane (none today: every test here is pytest's);
- ``OPT_IN``: the one lane ``all`` leaves out although a pull request's CI gates on it, and why;
- ``UNSET_ENV``: variables removed before the engine starts (see the comment there);
- the ``--help`` text, which src/tests/unit/test_run_tests.py pins against docs/REFERENCE.md.

The script installs nothing, torch included: a lane runs with whatever torch the environment has. CI's unit and
integration jobs install the newest CPU build. conformance.yml and golden-regression.yml install
``torch==${TORCH_CONFORMANCE_VERSION}`` and ``torch==${TORCH_GOLDEN_VERSION}``, values their own ``env:`` blocks set,
so the engine expands them and the preflight checks that version. golden-regression's float goldens are calibrated on
that torch and on the Python its ``env:`` names, which the engine cannot check: ``--python`` chooses the interpreter.

The engine ships in juniper-ci-tools (``ENGINE_REQUIREMENT``), which the ``[test]`` extra installs, and so ``[all]``,
which every CI job that runs these tests installs: ``pip install -e ".[all]"``. Without it this script prints the
command that installs it and exits 3, the engine's UNAVAILABLE (nothing failed, and nothing could run). It does the
same for an engine outside that range: 0.10.0 imports, but registers ``src/tests/conformance`` and
``src/tests/performance`` as top-level packages and so refuses the conformance gating lane and performance-smoke,
which would end a run UNAVAILABLE with a message naming a lane rather than the engine.
"""

from __future__ import annotations

import os
import re
import shlex
import sys

# The juniper-ci-tools releases this spec is written for. The [test] extra asks for exactly this, and so must every
# later install of juniper-ci-tools in a workflow job that installs .[all] or .[test] (ci.yml's dependency-docs):
# src/tests/unit/test_run_tests.py checks both. 0.10.1 is the first engine that reads the conformance and
# performance-smoke lanes; the ceiling admits 0.11.x, by the Overtoad's ruling B of 2026-11-30 (juniper-ml's
# notes/JUNIPER_2026-11-29_JUNIPER-ECOSYSTEM_RUN-TESTS-ENGINE-0-11-0-DESIGN.md, § 9.4).
ENGINE_REQUIREMENT = "juniper-ci-tools>=0.10.1,<0.12.0"


def _unavailable(why: str) -> SystemExit:
    """Say why the engine cannot run and how to install it; the caller raises what this returns."""
    sys.stderr.write(f"run_tests.py: {why}\n")
    sys.stderr.write(f"  install it: {shlex.join([sys.executable, '-m', 'pip', 'install', ENGINE_REQUIREMENT])}\n")
    sys.stderr.write('  (pip install -e ".[all]" installs it, with everything the lanes need, as CI\'s jobs do)\n')
    return SystemExit(3)  # the engine's EXIT_UNAVAILABLE: nothing failed, and nothing could run


try:
    from juniper_ci_tools import run_tests as rt
except ImportError as exc:  # juniper-ci-tools is missing, or older than 0.10 (no run_tests module)
    raise _unavailable(f"the test runner's engine, juniper_ci_tools.run_tests, cannot be imported ({exc})") from None


def _release(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


# An engine outside the range is refused here, with what to install. 0.10.0 would otherwise refuse the conformance
# lane (a gating one, in `all`) and performance-smoke in its preflight, an UNAVAILABLE that names the lane, not the
# engine.
_FLOOR, _CEILING = re.fullmatch(r"juniper-ci-tools>=([\d.]+),<([\d.]+)", ENGINE_REQUIREMENT).groups()
_ENGINE = str(getattr(rt, "ENGINE_VERSION", "unknown"))
if not _release(_FLOOR) <= _release(_ENGINE) < _release(_CEILING):
    raise _unavailable(f"this spec needs {ENGINE_REQUIREMENT}; the installed engine is {_ENGINE}")

# The workflows each lane strategy reads. The package workflows' jobs are both named `test`, so they are read apart,
# and named by workflow: ci-cascor-model.yml -> cascor-model, ci-protocol.yml -> protocol.
MAIN_WORKFLOWS = ("ci.yml", "conformance.yml", "golden-regression.yml", "scheduled-tests.yml")
PACKAGE_WORKFLOWS = ("ci-cascor-model.yml", "ci-protocol.yml")

# The lanes a pull request's CI gates on that `all` leaves out, and why. security re-runs one test file the unit-tests
# lane also runs, with a variable that turns its skip into a failure, and needs a tool the [test] extra does not
# install. A name here that is no lane is a usage error, so this table cannot outlive a renamed job.
OPT_IN = {
    "security": "needs the gitleaks binary on PATH (or GITLEAKS_BIN): GITLEAKS_PARITY_REQUIRED makes its skip a failure",
}

# Removed from this process's environment before the engine starts, so no lane inherits them. CI never sets
# JUNIPER_CASCOR_LOG_DIR, but an operator's shell may: juniper-ml's experiment stacks set it for the service. Six
# unit tests assert the fallback for it unset (src/tests/unit/api/test_q6_log_dir_override.py's
# TestServiceTierOverride and src/tests/unit/api/test_service_launcher.py's TestResolveLogDir), and
# src/cascor_constants/constants.py reads it at import, so with it set they fail locally and pass in CI. The engine
# offers no way to unset a variable until 0.11.0's RepoSpec.unset_env, which replaces this.
UNSET_ENV = ("JUNIPER_CASCOR_LOG_DIR",)

_DESCRIPTION = """\
Run any subset of juniper-cascor's tests locally, with the commands CI runs.

The lanes come from the workflows on every run: each job that runs pytest is one (ci.yml's
unit-tests, quick-integration-tests, integration-tests and security; the WS-6 gates conformance
and golden-regression; scheduled-tests.yml's four nightly lanes; and one lane per package
workflow, cascor-model and protocol), with its test steps as CI runs them: its pytest options,
its env: blocks and its coverage gates. Every selected job runs (CI stops at the first failure),
each step in its own process group, and the results go to one log per step plus summary.json
under the primary checkout's tmp/. Nothing is installed: torch is whatever the environment has.
JUNIPER_CASCOR_LOG_DIR is removed first: CI never sets it, and six unit tests need it unset."""

_EPILOG = """\
selectors (any number; default: all):
  all                       every lane a pull request's CI gates on that the [all] extra can run:
                            unit-tests, quick-integration-tests, integration-tests, conformance,
                            golden-regression, cascor-model and protocol
  packages                  the two package lanes: cascor-model and protocol
  <lane>                    one CI job, as CI runs it, by its job id or without -tests:
                            unit-tests (unit): -m 'unit and not slow' on src/tests/unit with
                            coverage, then the coverage floor; quick-integration-tests
                            (quick-integration) and integration-tests (integration): -m
                            'integration and not slow' with --integration; conformance and
                            golden-regression: the WS-6 gates, serial and single-threaded, on the
                            torch their workflow pins; cascor-model and protocol: a package's tests
                            in its own directory, then its per-file coverage gate
  optional                  every lane `all` leaves out, each when named: security (needs the
                            gitleaks binary on PATH or in GITLEAKS_BIN), CI's re-run of
                            src/tests/unit/test_gitleaks_pr_scan.py with the variable that makes
                            its skip a failure; slow-unit-tests, slow-integration-tests,
                            long-running-tests and performance-smoke (scheduled-tests.yml, which CI
                            runs nightly, never on a pull request). Give long-running-tests and
                            performance-smoke --timeout 0: CI allows the first GitHub's 6-hour job
                            limit and the second's step 30 minutes, and this engine stops every
                            step at 15 minutes (it reads no timeout-minutes before 0.11.0)
  <test file>               a file under a gating lane's directory, by path, name or stem:
                            src/tests/unit/test_accuracy.py, test_accuracy.py, test_accuracy or
                            accuracy: the first lane holding it runs it alone, with the coverage
                            gates off. src/tests/integration's first lane is
                            quick-integration-tests, which deselects the golden tests, so name a
                            golden test by its lane and -k: golden-regression -k trajectory (and a
                            performance test the same way: performance-smoke -k baseline)
  '<glob>'                  every test file whose name matches: '*snapshot*'
  <file>::<Class>[::<test>]  one class or test; src.tests.unit.test_accuracy.TestX works too
  <directory>               a gating lane, by its test directory: src/tests/unit (unit-tests),
                            src/tests/integration (quick-integration-tests), src/tests/conformance
                            (conformance), juniper-cascor-model (cascor-model) and
                            juniper-cascor-protocol (protocol)
  unittest                  every suite a workflow runs with `python3 -m unittest` (none today)
  --changed adds the lanes and test files a change touches; --failed adds the failures of the last
  run.

examples:
  python3 util/run_tests.py                            everything, -j auto, past failures
  python3 util/run_tests.py unit                       the unit tests, then the coverage floor
  python3 util/run_tests.py accuracy -- -x -vv         one test file, pytest stops at a failure
  python3 util/run_tests.py src/tests/unit/test_accuracy.py::TestAccuracyShapes
  python3 util/run_tests.py unit -k snapshot           unit tests matching "snapshot" (floor off)
  python3 util/run_tests.py golden-regression -k trajectory   one golden test, by lane and -k
  python3 util/run_tests.py packages                   both packages' tests and per-file gates
  python3 util/run_tests.py --python "$VIRTUAL_ENV/bin/python" all
  python3 util/run_tests.py security                   needs the gitleaks binary on PATH
  python3 util/run_tests.py --timeout 0 long-running-tests performance-smoke
  python3 util/run_tests.py --changed                  what the branch touches (vs origin/main)
  python3 util/run_tests.py --failed                   the failures of the last run, again
  python3 util/run_tests.py --list optional            what a selector selects; runs nothing

exit codes:
  0    every selected job passed (a job that failed alongside others and passed alone counts,
       and is listed)
  1    at least one job failed or timed out
  2    usage or configuration error: an unknown selector, a workflow it cannot parse
  3    nothing failed, but at least one selected job could not run (UNAVAILABLE), or the
       engine is missing or outside ENGINE_REQUIREMENT
  5    no test ran: -k, or the test a selector named, matched nothing in any selected job
  130  interrupted; summary.json holds the jobs that finished

Logs: the primary checkout's tmp/run-tests/<checkout name>/<UTC stamp>/ (one log per step,
summary.json, summary.txt; never pruned). Full documentation: docs/REFERENCE.md,
§ Running Tests Locally."""

SPEC = rt.RepoSpec(
    project="juniper-cascor",
    script=__file__,
    lanes=(
        rt.unittest_lane(),
        rt.job_lanes(workflows=MAIN_WORKFLOWS),
        rt.job_lanes(workflows=PACKAGE_WORKFLOWS, jobs=("test",), name=rt.workflow_stem("ci-"), groups=("packages",)),
    ),
    opt_in=OPT_IN,
    strip_suffix="-tests",
    docs="docs/REFERENCE.md, 'Running Tests Locally'",
    description=_DESCRIPTION,
    epilog=_EPILOG,
)


def main(argv: list[str] | None = None) -> int:
    """Run the engine on this spec, with ``UNSET_ENV`` removed from the environment every lane inherits."""
    for name in UNSET_ENV:
        os.environ.pop(name, None)
    return rt.main(SPEC, argv)


if __name__ == "__main__":
    raise SystemExit(main())
