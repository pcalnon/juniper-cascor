"""
Pin util/run_tests.py, the local test runner: juniper-cascor's spec, against the real workflows.

util/run_tests.py is a thin spec over the shared engine, ``juniper_ci_tools.run_tests`` (juniper-ci-tools, which the
``[test]`` extra installs, and with it ``[all]``). The engine's own suite -- selection, running, the exit codes,
``--changed``, on fake checkouts -- is juniper-ml's ``juniper-ci-tools/tests/test_run_tests.py``. This file pins what
is juniper-cascor's own, against the real workflows (no test runs):

- every workflow job that runs pytest is a lane, and only those, so the spec's two workflow lists cannot miss a
  workflow that starts running pytest; ``all`` is the seven lanes a pull request gates on, security is opt-in and
  scheduled-tests.yml's four lanes are optional; unit-tests runs ``-m "unit and not slow"`` on ``src/tests/unit`` (so
  CI collects this file, which is marked unit) and then the floor CI's ``env:`` sets; the WS-6 gates keep their
  serial, single-threaded environment and check the torch their workflow pins; each package lane runs in its own
  directory and then its per-file gate; ``--list`` runs nothing, and ``--dry-run`` writes nothing and routes every
  report CI writes into the checkout (``reports/``, and the ``coverage.json`` each per-file gate reads) to the run
  directory;
- the engine is the one CI installs: the ``[test]`` extra asks for ``ENGINE_REQUIREMENT`` and ``[all]`` takes
  ``[test]``; every later ``pip install`` of juniper-ci-tools in a job that installs this checkout's ``.[all]`` or
  ``.[test]`` asks for the same range (another would replace the engine the job's tests ran with); the installed
  juniper-ci-tools is in that range; without it, or with an engine outside it, the script says how to install it and
  exits 3; and the script removes ``JUNIPER_CASCOR_LOG_DIR`` before the engine starts;
- every option ``--help`` lists, and every lane and its other names, appears in docs/REFERENCE.md's "Running Tests
  Locally" section; AGENTS.md points at the runner and its range; and in ``RANGE_FILES`` (that section's file, and the
  guides that install the test dependencies by hand) every juniper-ci-tools range is ``ENGINE_REQUIREMENT``.

It uses only the engine's public API (``__all__``: ``discover``, the ``Lane`` / ``Job`` / ``Step`` records,
``RepoSpec``, ``build_parser``, ``main``, and the command line), so a patch release of the engine, which may change
anything else, cannot break it. A workflow change the runner cannot read fails here, in the pull request that makes it
(CI's unit-tests job collects this file), instead of on the next person's machine. Loading util/run_tests.py needs the
engine, so an environment without it stops at this file's collection: ``pip install -e ".[all]"`` installs it.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import re
import runpy
import shlex
import subprocess  # nosec B404 - runs this repo's runner with a fixed argv
import sys
import tempfile
import tomllib
import unittest
import unittest.mock
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNNER = REPO_ROOT / "util" / "run_tests.py"
REFERENCE = REPO_ROOT / "docs" / "REFERENCE.md"
AGENTS = REPO_ROOT / "AGENTS.md"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
SECTION = "## Running Tests Locally"
ENGINE_PIN = re.compile(r"juniper-ci-tools[^\"'\s]*")
# A juniper-ci-tools version range as prose and scripts state one (`juniper-ci-tools>=0.10.1,<0.12.0`): comparators and
# versions only, so neither a path (juniper-ci-tools/tests/...), a quote, an escape nor a full stop is read as part of it.
STATED_RANGE = re.compile(r"juniper-ci-tools[<>=!~]=?\d+(?:\.\d+)*(?:,[<>=!~]=?\d+(?:\.\d+)*)*")
# The files whose every juniper-ci-tools range is the engine's: docs/REFERENCE.md, and the guides that install the test
# dependencies by hand, without the [test] extra (an environment built from one must hold the engine this file loads).
# AGENTS.md is not one: its Sequence Safety section states the screens' own range.
RANGE_FILES = ("docs/REFERENCE.md", "docs/testing/ENVIRONMENT_SETUP.md", "docs/install/ENVIRONMENT_SETUP.md", "docs/ci_cd/QUICK_START.md", "docs/ci_cd/ENVIRONMENT_SETUP.md")
# The extras a `pip install` line asks of a directory: `.[all]`, or `".[test,full]"`.
DIRECTORY_EXTRAS = re.compile(r"(?<![\w/-])\.\[([^\]]*)\]")
# The lanes a pull request's CI gates on, in discovery order: ci.yml's three, the two WS-6 gates, the two packages.
GATING = ["unit-tests", "quick-integration-tests", "integration-tests", "conformance", "golden-regression", "cascor-model", "protocol"]
SCHEDULED = ["slow-unit-tests", "slow-integration-tests", "long-running-tests", "performance-smoke"]
OPTIONAL = ["security", *SCHEDULED]
# The WS-6 gates: lane, workflow, the env: variable that pins their torch, and their marker.
WS6_GATES = (("conformance", "conformance.yml", "TORCH_CONFORMANCE_VERSION", "conformance"), ("golden-regression", "golden-regression.yml", "TORCH_GOLDEN_VERSION", "golden"))
PACKAGES = (("cascor-model", "juniper-cascor-model"), ("protocol", "juniper-cascor-protocol"))
SINGLE_THREAD = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "CASCOR_NUM_PROCESSES")
LOG_DIR_VARIABLE = "JUNIPER_CASCOR_LOG_DIR"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_tests_under_test", RUNNER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # @dataclass resolves annotations through sys.modules
    try:
        spec.loader.exec_module(module)
    except SystemExit as exc:
        # The script exits 3 when its engine is missing or outside its range. Raised from here, that SystemExit would
        # be a pytest INTERNALERROR that stops the whole session; an ImportError is a collection error of this file
        # alone, which names the fix and lets the rest of the run go on (pyproject.toml: --continue-on-collection-errors).
        wanted = re.search(r'^ENGINE_REQUIREMENT = "([^"]+)"', RUNNER.read_text(encoding="utf-8"), re.M)
        requirement = wanted.group(1) if wanted else "juniper-ci-tools"
        raise ImportError(f"util/run_tests.py exited {exc.code} on import: its engine, juniper_ci_tools.run_tests, is missing or outside {requirement}. Install it with: {sys.executable} -m pip install '{requirement}' (pip install -e \".[all]\" installs it, with everything the lanes need)") from None
    return module


RT = _load_runner()


def _repo_tmp() -> Path:
    """This checkout's gitignored tmp/: on a CI runner the default temp directory is the system one."""
    path = REPO_ROOT / "tmp"
    path.mkdir(exist_ok=True)
    return path


def _run(*args: str, timeout: float = 300) -> subprocess.CompletedProcess:
    argv = [sys.executable, str(RUNNER), "--color", "never", *args]
    return subprocess.run(argv, cwd=REPO_ROOT, capture_output=True, text=True, check=False, timeout=timeout)  # nosec B603 - this repo's runner, fixed argv


def _listed_lanes(stdout: str) -> list[str]:
    """The lanes a ``--list`` names: its lines that start in the first column, but the groups line."""
    return [line.split()[0] for line in stdout.splitlines() if line and not line.startswith((" ", "groups:"))]


def _plan(stdout: str) -> dict[str, list[list[str]]]:
    """The words of every command a ``--dry-run`` plans, by lane: its ``[lane] job`` lines, then ``$ (cd DIR && ...)``."""
    plan: dict[str, list[list[str]]] = {}
    lane = ""
    for line in stdout.split("\nPlan\n", 1)[-1].splitlines():
        text = line.strip()
        if text.startswith("[") and "]" in text:
            lane = text[1 : text.index("]")]
        elif text.startswith("$ (") and text.endswith(")"):
            plan.setdefault(lane, []).append(shlex.split(text[len("$ (") : -1]))
    return plan


def _value(words: list[str], prefix: str) -> str:
    """The value of the one word that starts with ``prefix`` (``COVERAGE_FILE=``, ``--cov-report=json:``)."""
    (found,) = [word[len(prefix) :] for word in words if word.startswith(prefix)]
    return found


def _release(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


def _aliases(lanes: dict) -> dict[str, str]:
    """The other names a lane answers to, by the rule the engine documents: its name without the spec's suffix, and a
    gating test lane's directory. test_every_alias_names_its_lane holds this to what the command line accepts."""
    suffix = RT.SPEC.strip_suffix
    aliases = {name[: -len(suffix)]: name for name in lanes if suffix and name.endswith(suffix) and len(name) > len(suffix)}
    for name, lane in lanes.items():
        if lane.is_package and not lane.optional and lane.package_dir is not None:
            aliases.setdefault(lane.package_dir.relative_to(REPO_ROOT).as_posix(), name)
    return {alias: name for alias, name in aliases.items() if alias not in lanes and alias not in RT.SPEC.groups}


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _jobs(path: Path) -> dict:
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("jobs") or {}


def _events(workflow: dict) -> set[str]:
    on = workflow.get("on", workflow.get(True))  # YAML 1.1 reads a bare `on:` key as True
    return set(on) if isinstance(on, (dict, list)) else {on}


def _marker_expression(argv: list[str]) -> str:
    """The value of pytest's ``-m`` in a ``python -m pytest ...`` command: the first ``-m`` after ``pytest``."""
    return argv[argv.index("-m", argv.index("pytest") + 1) + 1]


def _directory_installs(job: dict) -> list[tuple[str, set[str], str]]:
    """(working directory, extras, line) for each ``pip install`` of a directory's extras in the job's steps."""
    default = ((job.get("defaults") or {}).get("run") or {}).get("working-directory") or "."
    found = []
    for step in job.get("steps") or []:
        directory = str(step.get("working-directory") or default)
        for line in str(step.get("run") or "").splitlines():
            line = line.strip()
            if line.startswith("#") or not re.search(r"\bpip3? install\b", line):
                continue
            for extras in DIRECTORY_EXTRAS.findall(line):
                found.append((directory.rstrip("/") or ".", {extra.strip() for extra in extras.split(",")}, line))
    return found


def _ci_tools_installs(job: dict) -> list[str]:
    lines = [line.strip() for step in job.get("steps") or [] for line in str(step.get("run") or "").splitlines()]
    return [line for line in lines if not line.startswith("#") and re.search(r"\bpip3? install\b", line) and "juniper-ci-tools" in line]


def _extras(pyproject: Path) -> dict[str, list[str]]:
    return tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"].get("optional-dependencies") or {}


# ---------------------------------------------------------------------------------------------------------------
# The real workflows
# ---------------------------------------------------------------------------------------------------------------


class RealWorkflowsTest(unittest.TestCase):
    """The spec reads this checkout's workflows, and reads them the way CI runs them."""

    lanes: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls.lanes = RT.rt.discover(REPO_ROOT, RT.SPEC)

    def test_every_job_that_runs_pytest_is_a_lane_and_only_those(self) -> None:
        # The spec names the workflows it reads (MAIN_WORKFLOWS, PACKAGE_WORKFLOWS), so a workflow that starts running
        # pytest outside both lists would be no lane: this reads every workflow, whatever the spec names.
        expected = []
        for path in sorted(WORKFLOWS.glob("*.yml")):
            for job_id, job in _jobs(path).items():
                runs = [str(step.get("run") or "") for step in job.get("steps") or [] if not str(step.get("name") or "").startswith("Report")]
                if any(re.search(r"^\s*(?:pytest|python3? -m pytest)\b", run, re.M) for run in runs):
                    expected.append(f".github/workflows/{path.name} > {job_id}")
        self.assertEqual(len(expected), 12, "a workflow job started or stopped running pytest: check the spec's two workflow lists, then this count")
        self.assertEqual(sorted(lane.source for name, lane in self.lanes.items() if name != "unittest"), sorted(expected))
        self.assertFalse(set(RT.MAIN_WORKFLOWS) & set(RT.PACKAGE_WORKFLOWS), "a workflow both strategies read gives two lanes per job")

    def test_all_is_the_lanes_a_pull_request_gates_on(self) -> None:
        self.assertEqual([name for name, lane in self.lanes.items() if lane.jobs and not lane.optional], GATING)
        self.assertEqual([name for name, lane in self.lanes.items() if lane.optional], OPTIONAL)
        self.assertEqual(sorted(RT.OPT_IN), ["security"])
        self.assertEqual(self.lanes["security"].why, RT.OPT_IN["security"])
        self.assertEqual(RT.SPEC.groups, ("all", "packages", "optional"))
        for group, lanes in (("all", GATING), ("packages", ["cascor-model", "protocol"]), ("optional", OPTIONAL)):
            with self.subTest(group=group):
                proc = _run("--list", group, timeout=120)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(_listed_lanes(proc.stdout), lanes)

    def test_unit_tests_runs_pytest_on_src_tests_unit_then_the_floor(self) -> None:
        lane = self.lanes["unit-tests"]
        steps = lane.jobs[0].steps
        self.assertEqual([step.label for step in steps], ["pytest", "coverage-floor"])
        self.assertIn("src/tests/unit", steps[0].argv, "unit-tests no longer runs pytest on src/tests/unit, so CI no longer collects this file")
        self.assertEqual(_marker_expression(steps[0].argv), "unit and not slow", "unit-tests' marker expression changed: this file is marked unit, and must stay selected")
        self.assertEqual(pytestmark.name, "unit", "this file must stay marked unit, or unit-tests deselects it")
        floor = _workflow("ci.yml")["env"]["COVERAGE_FAIL_UNDER"]
        self.assertIn(f"--fail-under={floor}", steps[1].argv, "the floor did not read COVERAGE_FAIL_UNDER from ci.yml's env")
        self.assertEqual(lane.package_dir, REPO_ROOT / "src" / "tests" / "unit")
        self.assertEqual(lane.pythonpath, [REPO_ROOT])
        self.assertIn("juniper_cascor", lane.packages)
        self.assertTrue(any(arg.startswith("--junitxml=") for arg in steps[0].argv), "CI's junit report moved or vanished: the run directory receives it")

    def test_the_ws6_gates_run_serially_on_the_torch_their_workflow_pins(self) -> None:
        for name, workflow, variable, marker in WS6_GATES:
            with self.subTest(lane=name):
                lane = self.lanes[name]
                (step,) = lane.jobs[0].steps
                pinned = _workflow(workflow)["env"][variable]
                self.assertIn(f"torch=={pinned}", lane.requirements, f"{workflow}'s torch pin is not expanded, so the preflight would not check it")
                self.assertEqual({key: lane.env.get(key) for key in SINGLE_THREAD}, dict.fromkeys(SINGLE_THREAD, "1"))
                self.assertEqual(_marker_expression(step.argv), marker)
                self.assertTrue({f"--{marker}", "--slow", "--integration"} <= set(step.argv), "a gate's tests also carry the slow and integration markers, which src/tests/conftest.py skips without their options")
                self.assertFalse([arg for arg in step.argv if arg == "-n" or arg.startswith(("-n", "--numprocesses", "--dist"))], "a WS-6 gate runs serially, never under xdist")

    def test_the_scheduled_lanes_are_optional_because_no_pull_request_runs_their_workflow(self) -> None:
        workflow = _workflow("scheduled-tests.yml")
        self.assertFalse(_events(workflow) & {"pull_request", "push"}, "scheduled-tests.yml now runs on pull requests or pushes: its lanes join all")
        for name in SCHEDULED:
            with self.subTest(lane=name):
                self.assertEqual(self.lanes[name].workflow.name, "scheduled-tests.yml")
                self.assertTrue(self.lanes[name].optional)
                self.assertIn("never on a pull request", self.lanes[name].why)

    def test_the_opt_in_lane_sets_the_variable_that_makes_a_skip_a_failure(self) -> None:
        (security,) = self.lanes["security"].jobs[0].steps
        self.assertEqual(security.env, {"GITLEAKS_PARITY_REQUIRED": "1"})
        self.assertIn("src/tests/unit/test_gitleaks_pr_scan.py", security.argv)
        self.assertIn("--noconftest", security.argv)
        self.assertTrue(self.lanes["security"].left_out, "the scans were not left out")

    def test_each_package_lane_runs_in_its_directory_then_gates_per_file(self) -> None:
        for name, directory in PACKAGES:
            with self.subTest(lane=name):
                lane = self.lanes[name]
                steps = lane.jobs[0].steps
                self.assertEqual([step.label for step in steps], ["pytest", "coverage-gate"])
                self.assertEqual({step.cwd for step in steps}, {REPO_ROOT / directory})
                self.assertEqual(lane.pythonpath, [REPO_ROOT / directory], f"the job's editable install of {directory} is not read as this checkout's")
                self.assertEqual(lane.groups, ("packages",))
                self.assertIn("--enforce", steps[1].argv)
        self.assertIn("--cov-fail-under=95", self.lanes["protocol"].jobs[0].steps[0].argv)

    def test_the_unittest_lane_holds_what_workflows_run_with_unittest(self) -> None:
        found = sorted({suite for path in WORKFLOWS.glob("*.yml") for suite in re.findall(r"^\s*python3? -m unittest(?: -\w+)* (\S+\.py)", path.read_text(encoding="utf-8"), re.M)})
        self.assertEqual(sorted(job.id for job in self.lanes["unittest"].jobs), found)

    def test_every_alias_names_its_lane(self) -> None:
        aliases = _aliases(self.lanes)
        expected = {
            "unit": "unit-tests",
            "quick-integration": "quick-integration-tests",
            "integration": "integration-tests",
            "slow-unit": "slow-unit-tests",
            "slow-integration": "slow-integration-tests",
            "long-running": "long-running-tests",
            "src/tests/unit": "unit-tests",
            "src/tests/integration": "quick-integration-tests",
            "src/tests/conformance": "conformance",
            "juniper-cascor-model": "cascor-model",
            "juniper-cascor-protocol": "protocol",
        }
        self.assertEqual(aliases, expected)
        for alias, name in aliases.items():
            with self.subTest(alias=alias):
                proc = _run("--list", alias, timeout=120)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(_listed_lanes(proc.stdout), [name])

    def test_list_names_every_lane_and_runs_nothing(self) -> None:
        proc = _run("--list", "all", "optional", timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(_listed_lanes(proc.stdout), [name for name in self.lanes if name != "unittest"])
        self.assertNotIn("Running", proc.stdout)
        self.assertNotIn("Preflight", proc.stdout)

    def test_dry_run_writes_nothing_and_routes_the_reports(self) -> None:
        with tempfile.TemporaryDirectory(prefix="run-tests-", dir=_repo_tmp()) as tmp:
            logs = Path(tmp) / "logs"
            proc = _run("--dry-run", "--log-dir", str(logs), "all", "optional")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Plan", proc.stdout)
            text = proc.stdout.split("Plan", 1)[1]
            for option in ("--junitxml=", "--cov-report=xml:", "--cov-report=html:", "--cov-report=json:"):
                with self.subTest(option=option):
                    self.assertIn(f"{option}{logs}", text)
            self.assertNotIn("reports/", text, "a report path still points into the checkout")
            plan = _plan(proc.stdout)
            self.assertEqual(list(plan), [name for name in self.lanes if name != "unittest"])
            pytest_run, floor = plan["unit-tests"]
            self.assertEqual(_value(pytest_run, "COVERAGE_FILE="), _value(floor, "COVERAGE_FILE="), "the floor reads another coverage data file than the one pytest wrote")
            self.assertTrue(_value(pytest_run, "COVERAGE_FILE=").startswith(str(logs)))
            for name, _directory in PACKAGES:
                with self.subTest(gate=name):
                    pytest_run, gate = plan[name]
                    written = _value(pytest_run, "--cov-report=json:")
                    self.assertEqual(gate[gate.index("--coverage-json") + 1], written, "the per-file gate reads another coverage.json than the one pytest wrote")
                    self.assertTrue(written.startswith(str(logs)), f"{name}'s coverage.json goes to {written}, not the run directory")
            self.assertFalse(logs.exists(), "a dry run created the log directory")


# ---------------------------------------------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------------------------------------------


class EngineTest(unittest.TestCase):
    """The spec runs the engine CI installs, and every install asks for the same range."""

    def test_the_spec_is_one_for_the_installed_engine(self) -> None:
        self.assertEqual(RT.rt.__name__, "juniper_ci_tools.run_tests")
        self.assertIsInstance(RT.SPEC, RT.rt.RepoSpec)
        self.assertEqual(Path(RT.SPEC.script).resolve(), RUNNER.resolve())
        self.assertEqual(RT.SPEC.project, tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["name"])

    def test_the_installed_engine_is_in_the_specs_range(self) -> None:
        match = re.fullmatch(r"juniper-ci-tools>=([\d.]+),<([\d.]+)", RT.ENGINE_REQUIREMENT)
        self.assertIsNotNone(match, RT.ENGINE_REQUIREMENT)
        have = importlib.metadata.version("juniper-ci-tools")
        self.assertTrue(_release(match.group(1)) <= _release(have) < _release(match.group(2)), f"juniper-ci-tools {have} is outside {RT.ENGINE_REQUIREMENT}")

    def test_the_test_extra_asks_for_the_engine_and_all_takes_it(self) -> None:
        extras = _extras(REPO_ROOT / "pyproject.toml")
        self.assertIn(RT.ENGINE_REQUIREMENT, extras["test"], "every job that collects src/tests/unit installs [test], and this file loads the runner")
        (everything,) = extras["all"]
        name, _, wanted = everything.partition("[")
        self.assertEqual(name, "juniper-cascor")
        self.assertIn("test", [extra.strip() for extra in wanted.rstrip("]").split(",")], "CI's test jobs install .[all]: it must keep taking [test], which carries the engine")

    def test_no_job_that_installs_this_checkouts_test_extra_installs_another_engine(self) -> None:
        # A job that installs this checkout's .[all] or .[test] has the engine from [test]; a later juniper-ci-tools
        # install with another range would replace it. The package workflows install their own package's extras, in
        # its directory: those carry no engine (checked below), so their per-file gate's own pin replaces nothing.
        installers, checked, package_jobs = [], [], []
        for path in sorted(WORKFLOWS.glob("*.yml")):
            for job_id, job in _jobs(path).items():
                installs = _directory_installs(job)
                where = f"{path.name} > {job_id}"
                if any(directory == "." and extras & {"all", "test"} for directory, extras, _line in installs):
                    installers.append(where)
                    for line in _ci_tools_installs(job):
                        checked.append(where)
                        with self.subTest(job=where, line=line):
                            self.assertEqual(ENGINE_PIN.findall(line), [RT.ENGINE_REQUIREMENT])
                for directory, extras, _line in installs:
                    if directory == ".":
                        continue
                    package_jobs.append(where)
                    with self.subTest(job=where, directory=directory):
                        carried = [requirement for extra in extras for requirement in _extras(REPO_ROOT / directory / "pyproject.toml").get(extra, []) if requirement.startswith("juniper-ci-tools")]
                        self.assertEqual(carried, [], f"{directory}'s extras now carry juniper-ci-tools: its job's later juniper-ci-tools install must then ask for {RT.ENGINE_REQUIREMENT}")
        self.assertEqual(checked, ["ci.yml > dependency-docs"], "the jobs that install the engine and then juniper-ci-tools again changed: check this test still reads them")
        self.assertIn("ci.yml > unit-tests", installers, "unit-tests no longer installs .[all] or .[test], so the job that collects this file has no engine")
        self.assertEqual(sorted(set(package_jobs)), ["ci-cascor-model.yml > test", "ci-protocol.yml > test"])

    def test_without_the_engine_the_script_says_how_to_install_it_and_exits_3(self) -> None:
        # -I -S: no site-packages and no PYTHON* variables, so juniper_ci_tools cannot be imported.
        env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
        argv = [sys.executable, "-I", "-S", str(RUNNER), "--list"]
        proc = subprocess.run(argv, cwd=REPO_ROOT, capture_output=True, text=True, check=False, timeout=60, env=env)  # nosec B603 - this repo's runner, fixed argv
        self.assertEqual(proc.returncode, 3, proc.stderr)
        self.assertEqual(proc.stdout, "")
        self.assertIn("juniper_ci_tools.run_tests", proc.stderr)
        self.assertIn(f"-m pip install '{RT.ENGINE_REQUIREMENT}'", proc.stderr)

    def test_an_engine_outside_the_range_is_refused_with_exit_3(self) -> None:
        # A stand-in juniper_ci_tools whose run_tests module reports another release. -S keeps the installed engine off
        # sys.path, so the stand-in is the one imported. 0.10.0 is the release that refuses the conformance lane.
        for version in ("0.10.0", "0.12.0", None):
            with self.subTest(version=version), tempfile.TemporaryDirectory(prefix="run-tests-", dir=_repo_tmp()) as tmp:
                package = Path(tmp) / "juniper_ci_tools"
                package.mkdir()
                (package / "__init__.py").write_text("", encoding="utf-8")
                (package / "run_tests.py").write_text("" if version is None else f'ENGINE_VERSION = "{version}"\n', encoding="utf-8")
                env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
                env.update(PYTHONPATH=tmp, PYTHONDONTWRITEBYTECODE="1")
                argv = [sys.executable, "-S", str(RUNNER), "--list"]
                proc = subprocess.run(argv, cwd=REPO_ROOT, capture_output=True, text=True, check=False, timeout=60, env=env)  # nosec B603 - this repo's runner, fixed argv
                self.assertEqual(proc.returncode, 3, proc.stderr)
                self.assertEqual(proc.stdout, "")
                self.assertIn(f"this spec needs {RT.ENGINE_REQUIREMENT}; the installed engine is {version or 'unknown'}", proc.stderr)
                self.assertIn(f"-m pip install '{RT.ENGINE_REQUIREMENT}'", proc.stderr)

    def test_the_script_removes_juniper_cascor_log_dir_before_the_engine_starts(self) -> None:
        # Run the script as `python3 util/run_tests.py` runs it, with the engine's main() replaced by a recorder.
        seen: dict = {}

        def engine_main(spec, argv=None):
            seen.update(spec=spec, argv=argv, value=os.environ.get(LOG_DIR_VARIABLE))
            return 0

        with unittest.mock.patch.dict(os.environ, {LOG_DIR_VARIABLE: str(_repo_tmp() / "cascor-logs")}), unittest.mock.patch.object(RT.rt, "main", engine_main), unittest.mock.patch.object(sys, "argv", [str(RUNNER), "--list"]), self.assertRaises(SystemExit) as raised:
            runpy.run_path(str(RUNNER), run_name="__main__")
        self.assertEqual(raised.exception.code, 0)
        self.assertEqual(seen["spec"].project, "juniper-cascor")
        self.assertIsNone(seen["value"], f"the engine started with {LOG_DIR_VARIABLE} set: every lane would inherit it")
        self.assertIn(LOG_DIR_VARIABLE, RT.UNSET_ENV)


# ---------------------------------------------------------------------------------------------------------------
# The documentation
# ---------------------------------------------------------------------------------------------------------------


class DocsTest(unittest.TestCase):
    """docs/REFERENCE.md documents the runner: every option --help lists, every lane and its other names; AGENTS.md
    points at it."""

    section: str

    @classmethod
    def setUpClass(cls) -> None:
        text = REFERENCE.read_text(encoding="utf-8")
        start = text.find(SECTION)
        end = text.find("\n## ", start + 1)
        cls.section = "" if start == -1 else text[start : end if end != -1 else len(text)]

    def test_the_section_exists_and_the_spec_names_it(self) -> None:
        self.assertTrue(self.section, f"docs/REFERENCE.md has no {SECTION!r} section")
        self.assertEqual(RT.SPEC.docs, f"docs/REFERENCE.md, '{SECTION.removeprefix('## ')}'", "the preflight's refusals point at another section")

    def test_every_option_is_documented(self) -> None:
        options = sorted({option for action in RT.rt.build_parser(RT.SPEC)._actions for option in action.option_strings if option not in ("-h", "--help")})
        missing = [option for option in options if f"`{option}" not in self.section and f"{option} " not in self.section and f"{option}`" not in self.section]
        self.assertEqual(missing, [], "options --help lists that the reference section does not document")

    def test_every_lane_and_group_is_documented_in_the_reference_and_the_help(self) -> None:
        lanes = RT.rt.discover(REPO_ROOT, RT.SPEC)
        for name in [*(name for name in lanes if name != "unittest"), *_aliases(lanes), *RT.SPEC.groups, "--changed", "--failed"]:
            with self.subTest(name=name):
                self.assertIn(f"`{name}`", self.section)
        for name in lanes:
            with self.subTest(help=name):
                self.assertIn(name, RT._EPILOG)

    def test_the_section_names_the_engine_its_install_and_what_differs_locally(self) -> None:
        for text in ("juniper_ci_tools.run_tests", 'pip install -e ".[all]"', "juniper-ci-tools/tests/test_run_tests.py", RT.ENGINE_REQUIREMENT, LOG_DIR_VARIABLE, "--timeout 0"):
            with self.subTest(text=text):
                self.assertIn(text, self.section)

    def test_agents_md_points_at_the_runner_and_its_engine(self) -> None:
        text = AGENTS.read_text(encoding="utf-8")
        self.assertIn("util/run_tests.py", text)
        self.assertIn(RT.ENGINE_REQUIREMENT, text)

    def test_every_stated_engine_range_is_the_specs(self) -> None:
        # A pin move (the floor rises to 0.11.0 in the pull request whose spec first uses a 0.11.0 field) must move
        # these too, or a guide keeps building environments this file cannot load in.
        for rel in RANGE_FILES:
            with self.subTest(file=rel):
                stated = STATED_RANGE.findall((REPO_ROOT / rel).read_text(encoding="utf-8"))
                self.assertTrue(stated, f"{rel} no longer states juniper-ci-tools's range: check this test still reads it")
                self.assertEqual(set(stated), {RT.ENGINE_REQUIREMENT})


if __name__ == "__main__":
    unittest.main()
