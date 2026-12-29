"""Record each trained candidate's largest |weight| and |bias|, in every process that imports candidate_unit.

Project: juniper-cascor
Sub-Project: ad-hoc tooling
Author: Paul Calnon
Created: 2026-12-29
Status: ad-hoc — evidence for the Overtoad's weight-bound ruling of 2026-12-29 (one shared bound of 20)
Retire when: the bound of 20 is merged and its effect has been re-measured.

Put this directory first on PYTHONPATH and set WEIGHT_PROBE_OUT to a JSONL file. Python imports ``sitecustomize``
at start-up in the test runner, the service, its candidate processes and remote workers alike; this module then
wraps ``CandidateUnit.train_detailed`` when ``candidate_unit.candidate_unit`` is first imported, and appends one line
per trained candidate. WEIGHT_PROBE_TAG labels the lines. Without WEIGHT_PROBE_OUT it does nothing.

WEIGHT_PROBE_FORCE_BOUND (a float) also replaces the shared result bound,
``_PROJECT_MODEL_CANDIDATE_RESULT_MAX_WEIGHT_MAGNITUDE``, as its module is first imported, so a run shows what a
refused candidate does to training. It needs the checkout that defines that constant.
"""

import importlib.abc
import importlib.util
import json
import os
import sys

_OUT = os.environ.get("WEIGHT_PROBE_OUT")
_TARGET = "candidate_unit.candidate_unit"
_BOUND_TARGET = "cascor_constants.constants_candidates.constants_candidates"
_FORCE_BOUND = os.environ.get("WEIGHT_PROBE_FORCE_BOUND")


def _force_bound(module):
    module._PROJECT_MODEL_CANDIDATE_RESULT_MAX_WEIGHT_MAGNITUDE = float(_FORCE_BOUND)


def _patch(module):
    cls = getattr(module, "CandidateUnit", None)
    if cls is None or getattr(cls.train_detailed, "_weight_probe", False):
        return
    original = cls.train_detailed

    def train_detailed(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        try:
            record = {
                "tag": os.environ.get("WEIGHT_PROBE_TAG", ""),
                "pid": os.getpid(),
                "w": float(self.weights.detach().abs().max()),
                "b": float(self.bias.detach().abs().max()),
                "n_in": int(self.weights.numel()),
                "corr": float(getattr(result, "correlation", 0.0) or 0.0),
                "lr": kwargs.get("learning_rate"),
                "epochs": getattr(result, "epochs_completed", None),
            }
            with open(_OUT, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        except Exception:  # the probe must never change a run
            pass
        return result

    train_detailed._weight_probe = True
    cls.train_detailed = train_detailed


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in (_TARGET, _BOUND_TARGET) or (name == _BOUND_TARGET and not _FORCE_BOUND):
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def wrapped(module):
            exec_module(module)
            _patch(module) if name == _TARGET else _force_bound(module)

        spec.loader.exec_module = wrapped
        return spec


if _OUT:
    sys.meta_path.insert(0, _Finder())
