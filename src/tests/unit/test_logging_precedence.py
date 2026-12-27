"""LR-33: LR-31's eight layers decide the cascor logger's level in order, in every distributed form.

Project:     juniper-cascor (src/'s copy; juniper-cascor-model/tests/test_logging_precedence.py runs it on the package and its wheel)

PLAN PR 2.7 of juniper-ml's logging plan (``notes/JUNIPER_2026-12-26_JUNIPER-ECOSYSTEM_LOGGING-IMPLEMENTATION-PLAN.md``).
``juniper_logging.testing.precedence_cases`` is the table: each adjacent pair of layers twice, with the
two values swapped, all eight at once, each alone, and cascor#814. Each case sets its layers through
cascor's own route for that layer, then emits one INFO record through the real emit path (a bound
logger whose own level is the object layer, else the class's) and checks that it appears exactly when
the deciding layer's value is INFO.

The routes: object ``Logger.bind(...).set_level``; class ``Logger.set_level``; ``JUNIPER_CASCOR_LOG_LEVEL``
and ``JUNIPER_LOG_LEVEL``; the logging YAML's ``juniper`` level, through the code that applies the
YAML (``Logger._apply_class_settings_to_yaml``); the project config mapping a host sets
(``Logger._project_config_settings``, then ``refresh_settings()``); the application constant
(``_LOGGER_LOG_LEVEL_NAME_CONSTANT``) and juniper-logging's project constant
(``_PROJECT_LOG_CONSTANTS["level"]``), each unset (``None``) unless the case sets it. Environment
layers are set before the module is imported unless the case lists them in ``after_import``.

One child process runs every case, each against a fresh copy of the logger module executed from the
file Python would import, so the table costs one torch import. By default the child imports this
source tree. With ``JUNIPER_CASCOR_MODEL_TEST_WHEEL=1`` it imports whatever is installed, and the test
requires that to be site-packages: CI's build job runs this file that way against the wheel it built
(LR-73).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest
from juniper_logging.testing import precedence_cases

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_WHEEL = os.environ.get("JUNIPER_CASCOR_MODEL_TEST_WHEEL") == "1"
CASES = precedence_cases()

pytestmark = pytest.mark.unit

_CHILD = r"""
import contextlib, importlib.util, io, json, os, sys
from juniper_logging.testing import precedence_cases

origin = importlib.util.find_spec("log_config.logger.logger").origin
ENV = {"app_env": "JUNIPER_CASCOR_LOG_LEVEL", "project_env": "JUNIPER_LOG_LEVEL"}
results = {}
for index, case in enumerate(precedence_cases()):
    for name in (*ENV.values(), "CASCOR_LOG_LEVEL"):
        os.environ.pop(name, None)
    for layer, value in case.settings.items():
        if layer in ENV and layer not in case.after_import:
            os.environ[ENV[layer]] = value
    spec = importlib.util.spec_from_file_location(f"_lr33_logger_{index}", origin)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    Logger = module.Logger
    module._LOGGER_LOG_LEVEL_NAME_CONSTANT = case.settings.get("app_constant")
    module._PROJECT_LOG_CONSTANTS["level"] = case.settings.get("project_constant")
    bound = Logger.bind("lr33")

    def project_config(value):
        Logger._project_config_settings = {"level": value}
        Logger.refresh_settings()

    routes = {
        "object": bound.set_level,
        "class": Logger.set_level,
        "app_env": lambda value: os.environ.__setitem__(ENV["app_env"], value),
        "project_env": lambda value: os.environ.__setitem__(ENV["project_env"], value),
        "app_config": lambda value: Logger._apply_class_settings_to_yaml({"loggers": {"juniper": {"level": value}}}),
        "project_config": project_config,
        "app_constant": lambda value: None,
        "project_constant": lambda value: None,
    }
    for layer, value in case.settings.items():
        if layer not in ENV or layer in case.after_import:
            routes[layer](value)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        bound.info("lr33-marker")
    results[case.id] = "lr33-marker" in buf.getvalue()
print("RESULT " + json.dumps({"logger": origin, "results": results}))
"""


def _run_cases(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("JUNIPER_CASCOR_LOG_", "JUNIPER_LOG_", "CASCOR_LOG_")) and k != "PYTHONPATH"}
    env.update({"JUNIPER_CASCOR_LOG_MODE": "12factor", "JUNIPER_CASCOR_LOG_DIR": str(tmp_path / "logs")})
    if not _WHEEL:
        env["PYTHONPATH"] = str(_PACKAGE_ROOT)
    proc = subprocess.run([sys.executable, "-c", _CHILD], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600, check=False)  # nosec B603
    assert proc.returncode == 0, proc.stderr[-3000:]
    result = json.loads(next(line for line in proc.stdout.splitlines() if line.startswith("RESULT "))[len("RESULT ") :])
    print("imported:", result["logger"])
    expected_root = Path(sysconfig.get_paths()["purelib"]).resolve() if _WHEEL else _PACKAGE_ROOT
    assert Path(result["logger"]).resolve().is_relative_to(expected_root), f"logger imported from {result['logger']}, expected under {expected_root}"
    return result["results"]


@pytest.fixture(scope="module")
def emitted(tmp_path_factory):
    return _run_cases(tmp_path_factory.mktemp("lr33"))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_the_higher_layer_decides(emitted, case):
    assert emitted[case.id] is (case.expected == "INFO"), f"{case.id}: {dict(case.settings)}; {case.expected_layer} ({case.expected}) should decide"


def test_the_table_covers_all_eight_layers_and_issue_814():
    assert {layer for case in CASES for layer in case.settings} == {"object", "class", "app_env", "project_env", "app_config", "project_config", "app_constant", "project_constant"}
    assert any(case.id == "issue-814" for case in CASES)


if __name__ == "__main__":
    # CI's build job runs this file as a script against the wheel it built, with
    # JUNIPER_CASCOR_MODEL_TEST_WHEEL=1 (ci-cascor-model.yml), as it runs test_logger_level_814.py.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        results = _run_cases(Path(tmp))
    test_the_table_covers_all_eight_layers_and_issue_814()
    failures = [case.id for case in CASES if results[case.id] is not (case.expected == "INFO")]
    if failures:
        raise SystemExit(f"FAIL: {failures}")
    print(f"PASS {len(CASES)} precedence cases")
