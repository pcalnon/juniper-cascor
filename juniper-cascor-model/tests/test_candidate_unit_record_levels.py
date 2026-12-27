"""A candidate's per-epoch records are DEBUG, and a training call's display_frequency decides its progress records.

Project:     juniper-cascor (juniper-cascor-model's copy of src/tests/unit/test_candidate_unit_record_levels.py)
Sub-Project: logging
Author:      Paul Calnon
License:     MIT License

WHY THIS FILE EXISTS
PR 2.6 of juniper-ml's logging plan (``notes/JUNIPER_2026-12-26_JUNIPER-ECOSYSTEM_LOGGING-IMPLEMENTATION-PLAN.md``):

* LR-64: ``Forward pass``, ``Calculating correlation``, ``Correlation result`` and ``Final correlation
  effectiveness`` were INFO, four records per candidate per epoch, so an INFO run of a pool of 16
  candidates for 400 epochs wrote about 25,600 of them. They are DEBUG now. The progress record
  (``Epoch N - Norm Output``), which ``src/tests/fixtures/log_envelope/marker_inventory.json`` pins at
  INFO, stays INFO.
* LR-65: ``train_detailed`` rebuilt its progress checker from the unit's own ``display_frequency``,
  so the ``display_frequency`` a call passed did nothing. The call's value decides now; ``None``
  (the default) uses the unit's.
"""

from __future__ import annotations

import contextlib
import io

import pytest
import torch

import candidate_unit.candidate_unit as candidate_unit_module
import log_config.logger.logger as logger_module

CandidateUnit = candidate_unit_module.CandidateUnit
Logger = logger_module.Logger

PER_EPOCH = ("Forward pass:", "Calculating correlation:", "Correlation result:", "Final correlation effectiveness:")
PROGRESS = "Norm Output:"
EPOCHS = 5


@pytest.fixture(autouse=True)
def class_settings(monkeypatch, tmp_path):
    """Leave the class settings as they were, and keep this file's records out of the shared log file."""
    print("imported:", candidate_unit_module.__file__, logger_module.__file__)
    monkeypatch.setattr(Logger, "_class_settings", {"dir": tmp_path, "mode": "12factor"}, raising=True)
    monkeypatch.setattr(Logger, "_resolved_settings", {}, raising=True)


def _train(unit_frequency, call_frequency="unset", level="INFO"):
    Logger.set_level(level)
    unit = CandidateUnit(CandidateUnit__input_size=2, CandidateUnit__random_seed=7, CandidateUnit__display_frequency=unit_frequency)
    x = torch.randn(16, 2, generator=torch.Generator().manual_seed(0))
    r = torch.randn(16, 1, generator=torch.Generator().manual_seed(1))
    kwargs = {} if call_frequency == "unset" else {"display_frequency": call_frequency}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = unit.train_detailed(x=x, epochs=EPOCHS, residual_error=r, learning_rate=0.01, **kwargs)
    assert result.epochs_completed == EPOCHS, "early stopping would change the counts below"
    return buf.getvalue()


def test_per_epoch_records_are_debug_and_the_progress_record_stays_info():
    at_info = _train(1, 1, level="INFO")
    assert [at_info.count(marker) for marker in PER_EPOCH] == [0, 0, 0, 0]
    assert at_info.count(PROGRESS) == EPOCHS
    at_debug = _train(1, 1, level="DEBUG")
    assert all(at_debug.count(f"[DEBUG] CandidateUnit: {'_calculate_correlation' if marker.startswith('Final') else 'train'}: {marker}") >= EPOCHS for marker in PER_EPOCH), at_debug[-2000:]


@pytest.mark.parametrize(
    "unit_frequency,call_frequency,records",
    [
        (1, 0, 0),  # the call turns progress off for a unit that would log every epoch
        (0, 2, 2),  # the call turns it on, every second epoch, for a unit that would log none
        (1, None, EPOCHS),  # None uses the unit's frequency
        (2, "unset", 2),  # so does leaving it out
    ],
)
def test_the_calls_display_frequency_decides_its_progress_records(unit_frequency, call_frequency, records):
    assert _train(unit_frequency, call_frequency).count(PROGRESS) == records
