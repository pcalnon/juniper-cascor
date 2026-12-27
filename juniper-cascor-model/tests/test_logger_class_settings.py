"""The class Logger resolves each logging setting when it is used, and a class setter outranks the environment.

Project:     juniper-cascor (juniper-cascor-model's copy of src/tests/unit/test_logger_class_settings.py)
Sub-Project: logging
Author:      Paul Calnon
License:     MIT License

WHY THIS FILE EXISTS
PLAN PR 2.1 of juniper-ml's ``notes/JUNIPER_2026-12-26_JUNIPER-ECOSYSTEM_LOGGING-IMPLEMENTATION-PLAN.md``
(LR-10, LR-20, LR-32). Until then the class level, directory and file were read from the environment at
import, so a variable set after ``import log_config`` was ignored and the file had no setter. Now
``JUNIPER_CASCOR_LOG_<PARAM>`` and ``JUNIPER_LOG_<PARAM>`` are read through juniper-logging's resolver at
the first use and after every class setter, below the class setters.

Each test loads a private copy of ``logger.py`` (a new class with its own settings), so nothing here moves
the class-wide state other tests read, and drives the real emit path.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys
from pathlib import Path

import pytest

LOGGER_SOURCE = Path(__file__).resolve().parents[1] / "log_config" / "logger" / "logger.py"
VARIABLES = ("JUNIPER_CASCOR_LOG_LEVEL", "CASCOR_LOG_LEVEL", "JUNIPER_LOG_LEVEL", "JUNIPER_CASCOR_LOG_DIR", "JUNIPER_LOG_DIR", "JUNIPER_CASCOR_LOG_FILE", "JUNIPER_LOG_FILE", "JUNIPER_CASCOR_LOG_MODE", "JUNIPER_LOG_MODE")


@pytest.fixture
def private_logger(monkeypatch, tmp_path):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("JUNIPER_CASCOR_LOG_DIR", str(tmp_path / "env-dir"))
    spec = importlib.util.spec_from_file_location("_pr21_private_logger_package", LOGGER_SOURCE)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "_pr21_private_logger_package", module)
    spec.loader.exec_module(module)
    print("imported:", module.__file__)
    return module.Logger


def _stdout(fn) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn()
    return buf.getvalue()


def test_level_variable_set_after_import_decides_at_first_use(private_logger, monkeypatch):
    monkeypatch.setenv("JUNIPER_CASCOR_LOG_LEVEL", "ERROR")
    assert "marker-info" not in _stdout(lambda: private_logger.info("marker-info"))
    assert "marker-error" in _stdout(lambda: private_logger.error("marker-error"))
    assert private_logger.get_level() == "ERROR"


def test_class_setter_outranks_the_environment_and_clearing_it_returns_to_it(private_logger, monkeypatch):
    monkeypatch.setenv("JUNIPER_CASCOR_LOG_LEVEL", "WARNING")
    monkeypatch.setenv("JUNIPER_LOG_LEVEL", "TRACE")  # the project variable ranks below the application one
    private_logger.set_level("DEBUG")
    assert "marker-debug" in _stdout(lambda: private_logger.debug("marker-debug"))
    private_logger.set_level(None)
    assert private_logger._log_level == "WARNING"
    assert "marker-info" not in _stdout(lambda: private_logger.info("marker-info"))
    monkeypatch.delenv("JUNIPER_CASCOR_LOG_LEVEL")
    private_logger.refresh_settings()
    assert private_logger.get_level() == "TRACE"


def test_assigning_log_level_is_the_class_setter_and_deleting_it_clears_it(private_logger, monkeypatch):
    monkeypatch.setenv("JUNIPER_CASCOR_LOG_LEVEL", "INFO")
    private_logger._log_level = "WARNING"  # the juniper-cambium adapter's route (LR-23)
    assert "marker-a" not in _stdout(lambda: private_logger.info("marker-a"))
    del private_logger._log_level
    assert "marker-b" in _stdout(lambda: private_logger.info("marker-b"))


def test_status_sits_between_info_and_warning(private_logger):
    private_logger.set_level("STATUS")
    out = _stdout(lambda: (private_logger.info("marker-info"), private_logger.status("marker-status")))
    assert "marker-info" not in out
    assert "[STATUS] marker-status" in out
    assert private_logger.STATUS == 22


def test_directory_and_file_setters_decide_where_records_go(private_logger, tmp_path):
    # PLAN PR 2.3: the default file name carries this process's PID, and only custom mode writes a file.
    assert private_logger._logging_file == str(tmp_path / "env-dir" / f"juniper_cascor.{os.getpid()}.log")
    private_logger.set_mode("custom")
    private_logger.set_level("INFO")
    private_logger.set_dir(tmp_path / "class-dir")
    private_logger.set_file("run.log")
    _stdout(lambda: private_logger.info("marker-file"))
    assert private_logger._logging_file == str(tmp_path / "class-dir" / "run.log")
    assert "marker-file" in (tmp_path / "class-dir" / "run.log").read_text()
    assert not (tmp_path / "env-dir" / f"juniper_cascor.{os.getpid()}.log").exists()
    with pytest.raises(ValueError):
        private_logger.set_file("nested/run.log")


def test_mode_resolves_from_the_environment_below_the_class_setter(private_logger, monkeypatch):
    monkeypatch.setenv("JUNIPER_LOG_MODE", "12factor")
    assert private_logger.get_mode() == "12factor"
    private_logger.set_mode("custom")
    assert private_logger.get_mode() == "custom"
    assert private_logger.get_format() == "text"
    assert private_logger.get_console() is True


def test_an_unknown_level_variable_never_raises_from_a_log_call(private_logger, monkeypatch, capsys):
    monkeypatch.setenv("JUNIPER_CASCOR_LOG_LEVEL", "LOUD")
    private_logger.info("marker-info")
    captured = capsys.readouterr()
    assert "marker-info" in captured.out
    assert "JUNIPER_CASCOR_LOG_LEVEL" in captured.err and "LOUD" in captured.err


def test_setters_parse_their_values_and_refuse_bad_ones(private_logger, monkeypatch):
    private_logger.set_format("JSON")
    private_logger.set_console("off")
    assert (private_logger.get_format(), private_logger.get_console()) == ("json", False)
    private_logger.set_console(True)
    assert private_logger.get_console() is True
    for setter, bad in ((private_logger.set_mode, "syslog"), (private_logger.set_format, "xml"), (private_logger.set_console, "maybe"), (private_logger.set_dir, "  ")):
        with pytest.raises(ValueError):
            setter(bad)
    monkeypatch.setenv("JUNIPER_CASCOR_LOG_CONSOLE", "0")
    private_logger.set_console(None)
    assert private_logger.get_console() is False
