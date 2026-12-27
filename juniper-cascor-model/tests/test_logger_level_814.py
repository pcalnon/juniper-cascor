"""cascor#814: the level a host gives the package logger decides what it prints (LR-33, LR-40, LR-73).

``juniper-cascor-model`` 0.1.0 printed INFO from a ``CandidateUnit`` built at WARNING (24 lines in 5
epochs) and after ``Logger.set_level("ERROR")``: its emit filter read state that ``set_level`` never
wrote, and its logger was on the drift test's allowlist, so ``src``'s fix (cascor#644) never reached
it. It also wrote its log inside the environment.

Each case runs in a fresh process, with ``JUNIPER_CASCOR_LOG_LEVEL`` set before import, and prints
the ``__file__`` it imported. By default the child imports this source tree. With
``JUNIPER_CASCOR_MODEL_TEST_WHEEL=1`` it imports whatever is installed, and the test requires that
to be site-packages: CI's build job runs this file that way against the wheel it built (LR-73),
because an editable install is not what consumers get.
"""

from __future__ import annotations

import json
import re
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_WHEEL = os.environ.get("JUNIPER_CASCOR_MODEL_TEST_WHEEL") == "1"

_CHILD = r"""
import contextlib, io, json, sys
import candidate_unit.candidate_unit as cu_mod
import log_config.logger.logger as lg_mod
from candidate_unit.candidate_unit import CandidateUnit
from log_config.logger.logger import Logger

out = {"candidate_unit": cu_mod.__file__, "logger": lg_mod.__file__, "logging_file": Logger._logging_file}
if "--path-only" in sys.argv:
    print("RESULT " + json.dumps(out))
    sys.exit(0)

def emitted(fn):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn()
    return buf.getvalue()

out["info_at_env_info"] = "marker-before" in emitted(lambda: Logger.info("marker-before"))
Logger.set_level("ERROR")
out["info_after_set_level_error"] = "marker-info" in emitted(lambda: Logger.info("marker-info"))
out["error_after_set_level_error"] = "marker-error" in emitted(lambda: Logger.error("marker-error"))

# The juniper-cambium adapter's route: assign WARNING to the three class attributes.
import_time_attrs = (Logger._level_logger_config, Logger._level_logger_name, Logger._log_level)
Logger.set_level("INFO")
Logger._level_logger_config = Logger._level_logger_name = Logger._log_level = "WARNING"
out["info_after_adapter_attrs_warning"] = "marker-adapter" in emitted(lambda: Logger.info("marker-adapter"))

if "--unit" in sys.argv:
    import torch
    Logger._level_logger_config, Logger._level_logger_name, Logger._log_level = import_time_attrs
    def train():
        unit = CandidateUnit(CandidateUnit__input_size=2, CandidateUnit__random_seed=7, CandidateUnit__candidate_index=3, CandidateUnit__log_level_name="WARNING")
        x = torch.randn(16, 2, generator=torch.Generator().manual_seed(0))
        r = torch.randn(16, 1, generator=torch.Generator().manual_seed(1))
        out["correlation_type"] = type(unit.train_detailed(x=x, epochs=5, residual_error=r, learning_rate=0.01, display_frequency=1).correlation).__name__
    text = emitted(train)
    out["info_lines_from_unit_at_warning"] = text.count("[INFO]")
    # Same (random_seed, candidate_index), same weights.
    a = CandidateUnit(CandidateUnit__input_size=2, CandidateUnit__random_seed=7, CandidateUnit__candidate_index=3, CandidateUnit__log_level_name="WARNING")
    b = CandidateUnit(CandidateUnit__input_size=2, CandidateUnit__random_seed=7, CandidateUnit__candidate_index=3, CandidateUnit__log_level_name="WARNING")
    out["same_seed_same_weights"] = bool(torch.equal(a.weights, b.weights) and torch.equal(a.bias, b.bias))

print("RESULT " + json.dumps(out))
"""


def _run(tmp_path, *args, **env_overrides):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "JUNIPER_CASCOR_LOG_DIR", "CASCOR_LOG_LEVEL")}
    env.update({"JUNIPER_CASCOR_LOG_LEVEL": "INFO", "JUNIPER_CASCOR_LOG_DIR": str(tmp_path / "logs")})
    if not _WHEEL:
        env["PYTHONPATH"] = str(_PACKAGE_ROOT)
    env.update(env_overrides)
    env = {k: v for k, v in env.items() if v is not None}
    proc = subprocess.run([sys.executable, "-c", _CHILD, *args], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600, check=False)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(next(line for line in proc.stdout.splitlines() if line.startswith("RESULT "))[len("RESULT ") :])
    print("imported:", result["candidate_unit"], result["logger"])
    expected_root = Path(sysconfig.get_paths()["purelib"]).resolve() if _WHEEL else _PACKAGE_ROOT
    for key in ("candidate_unit", "logger"):
        assert Path(result[key]).resolve().is_relative_to(expected_root), f"{key} imported from {result[key]}, expected under {expected_root}"
    return result


def test_set_level_and_adapter_attributes_silence_info(tmp_path):
    result = _run(tmp_path)
    assert result["info_at_env_info"], "control: INFO must print at JUNIPER_CASCOR_LOG_LEVEL=INFO"
    assert not result["info_after_set_level_error"], "Logger.set_level('ERROR') did not stop info()"
    assert result["error_after_set_level_error"], "control: error() must still print at ERROR"
    assert not result["info_after_adapter_attrs_warning"], "assigning WARNING to the three class attributes did not stop info()"


def test_unit_built_at_warning_prints_no_info(tmp_path):
    result = _run(tmp_path, "--unit")
    assert result["info_lines_from_unit_at_warning"] == 0
    assert result["correlation_type"] == "float"
    assert result["same_seed_same_weights"]


def test_default_log_directory_is_outside_the_environment(tmp_path):
    result = _run(tmp_path, "--path-only", JUNIPER_CASCOR_LOG_DIR=None, XDG_STATE_HOME=str(tmp_path / "state"))
    log_file = Path(result["logging_file"]).resolve()
    for prefix in {sys.prefix, sys.base_prefix, sysconfig.get_paths()["purelib"]}:
        assert not log_file.is_relative_to(Path(prefix).resolve()), f"log file {log_file} is inside {prefix}"
    if _WHEEL:
        assert log_file.parent == (tmp_path / "state" / "juniper" / "juniper-cascor" / "logs").resolve()
        assert re.fullmatch(r"juniper_cascor\.\d+\.log", log_file.name), log_file.name  # PLAN PR 2.3: one file per process


@pytest.mark.skipif(_WHEEL, reason="the source-tree run covers the checkout default")
def test_source_tree_default_is_unchanged(tmp_path):
    result = _run(tmp_path, "--path-only", JUNIPER_CASCOR_LOG_DIR=None)
    log_file = Path(result["logging_file"]).resolve()
    assert log_file.parent == (_PACKAGE_ROOT.parent / "logs").resolve()
    assert re.fullmatch(r"juniper_cascor\.\d+\.log", log_file.name), log_file.name  # PLAN PR 2.3: one file per process


if __name__ == "__main__":
    # CI's build job runs this file as a script against the wheel it built, with
    # JUNIPER_CASCOR_MODEL_TEST_WHEEL=1 (ci-cascor-model.yml). It is not a pytest lane: util/run_tests.py
    # installs nothing, so no local lane could reproduce a wheel-only job.
    import tempfile

    for case in (test_set_level_and_adapter_attributes_silence_info, test_unit_built_at_warning_prints_no_info, test_default_log_directory_is_outside_the_environment):
        with tempfile.TemporaryDirectory() as tmp:
            case(Path(tmp))
        print("PASS", case.__name__)
