#!/usr/bin/env python
"""Fixed-seed parity of candidate_weight_selection="last" with the behavior before the setting (design note 2026-12-24 §11.4, W2).

Project: Juniper / Sub-Project: juniper-cascor / Application: ad-hoc validation
Author: Paul Calnon / Version: 0.1.0 / License: MIT License

Trains CandidateUnits from a given ``src`` tree with fixed seeds, with and without early stopping, on one and on two
outputs, and prints a SHA-256 of every returned weight, bias and correlation. Run it against a tree without the
selector, and against a tree with it under ``--selection last``: equal digests mean "last" reproduces the old behavior.

    python util/ad-hoc/2026-12-26_candidate_weight_selection_last_parity.py <src-dir> [--selection last|best] [--learning-rate 0.5]
"""

import argparse
import hashlib
import sys

parser = argparse.ArgumentParser()
parser.add_argument("src")
parser.add_argument("--learning-rate", type=float, default=0.5)
parser.add_argument("--selection", default=None, help="pass CandidateUnit__weight_selection (omit for the tree's default)")
args = parser.parse_args()
sys.path.insert(0, args.src)

import torch  # noqa: E402

from candidate_unit.candidate_unit import CandidateUnit  # noqa: E402

digest = hashlib.sha256()
for seed in (3, 17, 42, 1234):
    for outputs in (1, 2):
        for early_stopping in (False, True):
            generator = torch.Generator().manual_seed(seed)
            x, residual = torch.randn(64, 4, generator=generator), torch.randn(64, outputs, generator=generator)
            kwargs = {"CandidateUnit__weight_selection": args.selection} if args.selection else {}
            unit = CandidateUnit(CandidateUnit__input_size=4, CandidateUnit__output_size=outputs, CandidateUnit__random_seed=seed, CandidateUnit__early_stopping=early_stopping, CandidateUnit__patience=5, CandidateUnit__log_level_name="WARNING", **kwargs)
            result = unit.train_detailed(x=x, epochs=60, residual_error=residual, learning_rate=args.learning_rate, display_frequency=100_000)
            for t in (unit.weights, unit.bias, torch.tensor([float(result.correlation)], dtype=torch.float64), torch.tensor([result.epochs_completed])):
                digest.update(t.detach().cpu().contiguous().numpy().tobytes())
print(digest.hexdigest())
