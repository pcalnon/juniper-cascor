"""A ``LogConfig`` logger's ``.verbose()`` and ``.trace()`` reach its handlers, from the caller's line (cascor#679).

Project:     juniper-cascor
Sub-Project: logging
Author:      Paul Calnon
License:     MIT License

WHY THIS FILE EXISTS
``LogConfig.__init__`` used to copy the custom ``Logger`` instance's level closures onto the named
``juniper`` logger with ``__get__``, which bound the ``juniper`` logger as the closure's ``message``:
every ``.verbose()`` / ``.trace()`` / ``.fatal()`` that its level admitted raised inside logging's
formatter (``--- Logging error ---`` on stderr) and the record was lost. Unbound, the closure still
emitted through the custom instance's handlers, never the ``juniper`` logger's file handler.
juniper-ml logging requirement LR-16.

WHY A SUBPROCESS
``LogConfig`` reconfigures the process-wide ``juniper`` logger with ``dictConfig``, and
``src/tests/conftest.py`` replaces parts of the logging system for the whole session; a fresh
process sees neither.
"""

from __future__ import annotations

import os
import subprocess  # nosec B404
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

SRC = Path(__file__).resolve().parents[2]

CHILD = """
import logging, logging.config
import log_config.log_config as m
from log_config.log_config import LogConfig
print("LOG_CONFIG_FILE", m.__file__)
log = LogConfig(_LogConfig__log_config=logging.config).get_logger()
log.setLevel(1)
for handler in log.handlers:
    handler.setLevel(1)
log.verbose("cascor679-verbose %s", "ARG")
log.trace("cascor679-trace %s", "ARG")
log.fatal("cascor679-fatal %s", "ARG")
"""


def test_custom_level_methods_reach_the_file_handler_from_the_callers_line(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("JUNIPER_CASCOR_LOG_LEVEL", "CASCOR_LOG_LEVEL")}
    env.update({"JUNIPER_CASCOR_LOG_DIR": str(tmp_path), "JUNIPER_CASCOR_LOG_MODE": "custom", "PYTHONPATH": str(SRC)})
    proc = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=300)  # nosec B603

    assert proc.returncode == 0, proc.stderr
    assert f"LOG_CONFIG_FILE {SRC / 'log_config' / 'log_config.py'}" in proc.stdout
    assert "--- Logging error ---" not in proc.stderr, proc.stderr
    log_files = list(tmp_path.glob("juniper_cascor.*.log"))  # PLAN PR 2.3: the child's own file, its PID in the name
    assert len(log_files) == 1, log_files
    records = [line for line in log_files[0].read_text(encoding="utf-8").splitlines() if "cascor679-" in line]
    assert [r.split("] ")[-1] for r in records] == ["cascor679-verbose ARG", "cascor679-trace ARG", "cascor679-fatal ARG"]
    assert ["[VERBOSE]" in records[0], "[TRACE]" in records[1], "[FATAL]" in records[2]] == [True, True, True]
    # stacklevel=2: the record names the caller (the child's `<string>`), not log_config.py's wrapper.
    assert all(r.startswith("[<string>:") for r in records), records
