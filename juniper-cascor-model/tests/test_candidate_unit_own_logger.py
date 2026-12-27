"""Each CandidateUnit has its own logger: its level is its own, and an omitted level is the class's.

Project:     juniper-cascor (juniper-cascor-model's copy of src/tests/unit/test_candidate_unit_own_logger.py)
Sub-Project: logging
Author:      Paul Calnon
License:     MIT License

WHY THIS FILE EXISTS
PLAN PR 2.2 of juniper-ml's ``notes/JUNIPER_2026-12-26_JUNIPER-ECOSYSTEM_LOGGING-IMPLEMENTATION-PLAN.md``
(LR-21, LR-86). Every unit used to bind the class ``Logger`` and call ``Logger.set_level`` on construction,
so building one unit moved every other unit's level: the probe row "unit A at WARNING after unit B at
INFO" printed 15 INFO lines from A in 5 epochs. Now each unit binds ``Logger.bind("candidate_unit")``.
"""

from __future__ import annotations

import contextlib
import io
import pickle

import pytest
import torch

import candidate_unit.candidate_unit as candidate_unit_module
import log_config.logger.logger as logger_module

CandidateUnit = candidate_unit_module.CandidateUnit
BoundLogger = logger_module.BoundLogger
Logger = logger_module.Logger

@pytest.fixture(autouse=True)
def class_settings(monkeypatch, tmp_path):
    """Leave the class settings as they were, and keep this file's records out of the shared log file."""
    print("imported:", candidate_unit_module.__file__, logger_module.__file__)
    monkeypatch.setattr(Logger, "_class_settings", {"dir": tmp_path}, raising=True)
    monkeypatch.setattr(Logger, "_resolved_settings", {}, raising=True)

def _unit(level=None, index=0):
    return CandidateUnit(CandidateUnit__input_size=2, CandidateUnit__random_seed=7, CandidateUnit__candidate_index=index, CandidateUnit__log_level_name=level)

def _train(unit):
    x = torch.randn(16, 2, generator=torch.Generator().manual_seed(0))
    r = torch.randn(16, 1, generator=torch.Generator().manual_seed(1))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        unit.train_detailed(x=x, epochs=5, residual_error=r, learning_rate=0.01, display_frequency=1)
    return buf.getvalue()

def test_building_a_unit_at_info_leaves_another_at_warning_quiet():
    Logger.set_level("INFO")
    unit_a = _unit("WARNING", index=0)
    _unit("INFO", index=1)
    assert _train(unit_a).count("[INFO]") == 0
    assert Logger.get_level() == "INFO", "building a unit moved the class level"

def test_a_unit_without_a_level_follows_the_class_level():
    unit = _unit()
    Logger.set_level("WARNING")
    assert _train(unit).count("[INFO]") == 0
    Logger.set_level("INFO")
    assert _train(unit).count("[INFO]") > 0

def test_guard_and_record_agree_for_each_unit():
    loud, quiet = _unit("TRACE", index=0), _unit("ERROR", index=1)
    for unit, expected in ((loud, True), (quiet, False)):
        assert unit.logger.isEnabledFor(Logger.TRACE) is expected
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            unit.logger.trace("marker-trace")
        assert ("marker-trace" in buf.getvalue()) is expected

def test_a_record_names_its_caller():
    unit = _unit("INFO")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        unit.logger.info("marker-caller")
    assert "test_candidate_unit_own_logger.py" in buf.getvalue()

def test_a_pickled_unit_keeps_its_own_level():
    restored = pickle.loads(pickle.dumps(_unit("ERROR")))
    assert isinstance(restored.logger, BoundLogger)
    assert restored.logger.get_level() == "ERROR"
    Logger.set_level("TRACE")
    assert restored.logger.get_level() == "ERROR"

def test_object_settings_fall_back_to_the_class(tmp_path):
    bound = Logger.bind("probe")
    Logger.set_dir(tmp_path / "class")
    assert bound.get_dir() == tmp_path / "class"
    bound.set_dir(tmp_path / "own")
    bound.set_file("own.log")
    bound.set_level("INFO")
    bound.set_mode("custom")  # PLAN PR 2.3: only custom mode writes a file
    with contextlib.redirect_stdout(io.StringIO()):
        bound.info("marker-own-file")
    assert "marker-own-file" in (tmp_path / "own" / "own.log").read_text()
    bound.set_mode("12factor")
    bound.set_format("json")
    bound.set_console(False)
    assert (bound.get_mode(), bound.get_format(), bound.get_console()) == ("12factor", "json", False)
    bound.set_mode(None)
    assert bound.get_mode() == Logger.get_mode()
    assert "own_level=True" in repr(bound)

@pytest.mark.parametrize("method,level", [("trace", "TRACE"), ("verbose", "VERBOSE"), ("debug", "DEBUG"), ("info", "INFO"), ("status", "STATUS"), ("warning", "WARNING"), ("error", "ERROR"), ("critical", "CRITICAL"), ("fatal", "FATAL")])
def test_every_emit_method_writes_its_level(method, level):
    bound = Logger.bind("probe", level="TRACE")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        getattr(bound, method)("marker %s", method)
    assert f"[{level}] marker {method}" in buf.getvalue()
