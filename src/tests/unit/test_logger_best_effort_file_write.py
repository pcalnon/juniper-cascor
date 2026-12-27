"""A log directory cascor cannot write never stops it: console records survive, one notice says so.

Project:     juniper-cascor
Sub-Project: logging
Author:      Paul Calnon
License:     MIT License

WHY THIS FILE EXISTS
LR-42 / LR-71 and the Overtoad's ruling C7 of 2026-12-24 (cascor#814): on any file-write failure
(read-only filesystem, permission, full disk) the logger falls back to the console, says so once
per process on stderr, and training continues, in the service and the CLI alike. Before this,
``Logger._log_at_level`` caught only ``FileNotFoundError`` and raised ``PermissionError`` out of
``Logger.info``; ``Logger.__init__``'s ``dictConfig`` (reached from every network constructor
through ``LogConfig``) raised ``ValueError: Unable to configure handler 'handler_file'``; and the
service's ``configure_logging`` raised from its ``RotatingFileHandler``.

WHY A SUBPROCESS
The notice is once per process, which only a fresh process can count. (Until 2026-12-26
``src/tests/conftest.py`` also stubbed ``Logger._log_at_level`` for the whole session.)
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
import logging, sys
import log_config.logger.logger as m
from log_config.logger.logger import Logger
from log_config.log_config import LogConfig
from api.observability import configure_logging
print("LOGGER_FILE", m.__file__)
Logger.set_level("INFO")
Logger.info("best-effort-record-1")
LogConfig()
configure_logging("INFO", "text")
Logger.info("best-effort-record-2")
logging.getLogger("best_effort.service").warning("best-effort-record-3")
print("FILE_HANDLERS", sum(isinstance(h, logging.FileHandler) for h in logging.getLogger().handlers))
"""

NOTICE = "juniper-cascor: cannot write log file"


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores directory permissions")
def test_read_only_log_directory_neither_raises_nor_loses_console_records(tmp_path):
    log_dir = tmp_path / "ro_logs"
    log_dir.mkdir()
    log_dir.chmod(0o555)
    try:
        env = {**os.environ, "JUNIPER_CASCOR_LOG_DIR": str(log_dir), "JUNIPER_CASCOR_LOG_MODE": "custom", "PYTHONPATH": str(SRC)}
        proc = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=300)  # nosec B603
    finally:
        log_dir.chmod(0o755)

    assert proc.returncode == 0, proc.stderr
    assert f"LOGGER_FILE {SRC / 'log_config' / 'logger' / 'logger.py'}" in proc.stdout
    assert "best-effort-record-1" in proc.stdout
    assert "best-effort-record-2" in proc.stdout
    assert proc.stderr.count(NOTICE) == 1, proc.stderr
    # PLAN PR 2.3: no handler opens a file of its own; the service's records reach the process's one sink, which
    # fails like the class path's, under the same single notice, while the console keeps them.
    assert "best-effort-record-3" in proc.stderr
    assert "FILE_HANDLERS 0" in proc.stdout
    assert list(log_dir.iterdir()) == []
