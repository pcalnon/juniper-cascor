"""The two logging modes, and one file per process with one rotation owner (juniper-ml logging plan, PR 2.3).

Project:     juniper-cascor
Sub-Project: logging
Author:      Paul Calnon
License:     MIT License

WHAT THIS PINS
* Custom mode: Path A (the class ``Logger``), Path B (the ``juniper`` logger the logging YAML
  configures) and Path C (the service's ``configure_logging``) write one file, ``juniper_cascor.<pid>.log``,
  and nothing else in the log directory (LR-43, LR-44).
* ``JUNIPER_CASCOR_LOG_LEVEL`` outranks the YAML's ``juniper`` level and its handler levels, so a
  VERBOSE record reaches the file at TRACE, and the service's root keeps TRACE instead of collapsing
  it to INFO (LR-31, LR-35, LR-36).
* 12-factor mode opens no file at all and the service writes stdout (LR-02, ruling C8).
* A forked child writes its own file, not its parent's (ruling C5).

WHY A SUBPROCESS
The YAML configures process-wide logging once (``Logger.SingletonLoggingConfigured``); a fresh
process starts unconfigured, as a real run does.
"""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

SRC = Path(__file__).resolve().parents[2]

CHILD = """
import json, logging, logging.config, os, sys
from log_config.logger.logger import Logger, ProcessFileHandler
from log_config.log_config import LogConfig
from api.observability import configure_logging

Logger.info("pr23-path-a")
path_b = LogConfig(_LogConfig__log_config=logging.config).get_logger()
path_b.verbose("pr23-path-b-verbose")
configure_logging()
logging.getLogger("pr23.service").log(1, "pr23-path-c-trace")
root = logging.getLogger()
child = None
if "--fork" in sys.argv:
    child = os.fork()
    if child == 0:
        Logger.info("pr23-forked-child")
        logging.getLogger("pr23.service").info("pr23-forked-child-root")
        os._exit(0)
    os.waitpid(child, 0)
print(json.dumps({
    "pid": os.getpid(),
    "child": child,
    "root_level": root.level,
    "juniper_level": path_b.level,
    "streams": [getattr(h, "stream", None) is sys.stdout for h in root.handlers if type(h) is logging.StreamHandler],
    "file_handlers": [type(h).__name__ for h in [*root.handlers, *path_b.handlers] if isinstance(h, (ProcessFileHandler, logging.FileHandler))],
}))
"""


def _run(tmp_path: Path, mode: str, *args: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("JUNIPER_CASCOR_LOG_", "JUNIPER_LOG_", "CASCOR_LOG_"))}
    env.update({"JUNIPER_CASCOR_LOG_DIR": str(tmp_path / "logs"), "JUNIPER_CASCOR_LOG_MODE": mode, "JUNIPER_CASCOR_LOG_LEVEL": "TRACE", "PYTHONPATH": str(SRC)})
    proc = subprocess.run([sys.executable, "-c", CHILD, *args], cwd=SRC, env=env, capture_output=True, text=True, timeout=300)  # nosec B603
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "--- Logging error ---" not in proc.stderr, proc.stderr[-3000:]
    return {"stdout": proc.stdout, **json.loads(proc.stdout.strip().splitlines()[-1])}


def test_custom_mode_writes_every_path_into_one_file_per_process(tmp_path):
    result = _run(tmp_path, "custom")
    assert sorted(p.name for p in (tmp_path / "logs").iterdir()) == [f"juniper_cascor.{result['pid']}.log"]
    text = (tmp_path / "logs" / f"juniper_cascor.{result['pid']}.log").read_text(encoding="utf-8")
    for marker in ("pr23-path-a", "[VERBOSE] pr23-path-b-verbose", "[TRACE] pr23-path-c-trace"):
        assert marker in text, marker
    assert (result["root_level"], result["juniper_level"]) == (1, 1)
    assert result["file_handlers"] == ["ProcessFileHandler", "ProcessFileHandler"]
    assert result["streams"] == [False]  # custom mode keeps the service's console on stderr


def test_twelve_factor_mode_opens_no_file_and_the_service_writes_stdout(tmp_path):
    result = _run(tmp_path, "12factor")
    assert not (tmp_path / "logs").exists()
    assert result["file_handlers"] == []
    assert result["streams"] == [True]
    for marker in ("pr23-path-a", "pr23-path-b-verbose"):
        assert marker in result["stdout"], marker  # LR-07: the same records, to stdout


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_writes_its_own_file(tmp_path):
    result = _run(tmp_path, "custom", "--fork")
    parent = (tmp_path / "logs" / f"juniper_cascor.{result['pid']}.log").read_text(encoding="utf-8")
    child = (tmp_path / "logs" / f"juniper_cascor.{result['child']}.log").read_text(encoding="utf-8")
    assert "pr23-forked-child" not in parent
    assert "pr23-forked-child" in child and "pr23-forked-child-root" in child
