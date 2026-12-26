#!/usr/bin/env python3
"""A real juniper-cascor-worker trains a candidate pool under candidate_weight_selection, compared with local training.

Project: juniper-cascor
Sub-Project: ad-hoc tooling
Author: Paul Calnon
Created: 2026-12-26
Status: ad-hoc — acceptance evidence for design note 2026-12-24 §11.6 (remote workers carry the setting)
Retire when: the release that carries §11.6 is out and its acceptance has been recorded.
Related: util/ad-hoc/2026-12-22_worker_pool_real_worker_e2e.py (the template); src/api/workers/shared_pool.py

Serves the cascor app of ``--cascor-root`` over real TCP (uvicorn, in a thread), starts ``--worker`` (a
juniper-cascor-worker console script, from whichever environment holds the worker and model versions under
test) as a subprocess against ``/ws/v1/workers``, and trains ONE fixed-seed candidate pool three ways:

* ``local``: ``_execute_sequential_training``, in this process;
* ``direct``: ``_dispatch_to_remote_workers``, every task to the worker, bypassing the dispatch gate, so a result
  the server refuses (§11.6, W10) shows up as missing;
* ``gated``: ``_execute_candidate_training`` with one local process, the cascade's own entry, which decides
  whether the pool may go remote at all (§11.6, W9) and retries refused or missing candidates locally.

Each remote candidate's weights, bias and correlation are compared with the local ones for the same seed. With
``--selection best`` or ``last`` the local pool is also trained under the other rule, to show the learning rate
makes the two rules differ. ``--selection none`` is for a server that predates the setting. One JSON line is
printed, and the arrays are written to ``--out`` (an .npz) for cross-run comparison.

Usage (from the checkout root, in JuniperCascor1):
    python util/ad-hoc/2026-12-26_remote_weight_selection_e2e.py --worker <path>/juniper-cascor-worker --selection best --input-scale 10 --learning-rate 0.5 --out tmp/rws/new-new-best.npz

At unit input scale the learning rates that separate the two rules (50) grow weights past the 100 that cascor's
remote result check refuses. Inputs scaled by 10 at learning rate 0.5 drive the pre-activation as lr 50 does at
unit scale, with weights a tenth the size.
Logs go to ``tmp/remote-weight-selection-e2e/`` of this checkout (never /tmp).
"""

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]


def _arrays(results) -> dict:
    """candidate_id -> (weights, bias, correlation) for every successful result."""
    out = {}
    for r in results:
        if r.success and r.candidate is not None:
            out[int(r.candidate_id)] = (r.candidate.weights.detach().numpy().copy(), r.candidate.bias.detach().numpy().copy(), float(r.correlation))
    return out


def _compare(a: dict, b: dict) -> dict:
    """Largest absolute weight, bias and correlation difference over the candidates both hold."""
    common = sorted(set(a) & set(b))
    if not common:
        return {"common": 0}
    return {
        "common": len(common),
        "max_weight_diff": max(float(np.max(np.abs(a[c][0] - b[c][0]))) for c in common),
        "max_bias_diff": max(float(np.max(np.abs(a[c][1] - b[c][1]))) for c in common),
        "max_corr_diff": max(abs(a[c][2] - b[c][2]) for c in common),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cascor-root", default=str(HERE), help="the checkout whose src/ serves and trains")
    parser.add_argument("--worker", required=True, help="the worker's console script")
    parser.add_argument("--selection", choices=["best", "last", "none"], required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--port", type=int, default=18301)
    parser.add_argument("--learning-rate", type=float, default=50.0)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--input-scale", type=float, default=1.0, help="scales the candidate inputs; a remote result with a weight above 100 is refused by cascor's result check")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    root = Path(args.cascor_root).resolve()
    sys.path.insert(0, str(root / "src"))
    import torch
    import uvicorn
    from api.app import create_app
    from api.settings import Settings
    from cascade_correlation.cascade_correlation import CascadeCorrelationNetwork
    from cascade_correlation.cascade_correlation_config.cascade_correlation_config import CascadeCorrelationConfig

    log_dir = HERE / "tmp" / "remote-weight-selection-e2e"
    log_dir.mkdir(parents=True, exist_ok=True)
    worker_log_path = log_dir / f"worker-{args.label or args.selection}.log"

    app = create_app(Settings(auto_start=False, host="127.0.0.1", port=args.port))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)

    worker_log = open(worker_log_path, "w")
    worker = subprocess.Popen([args.worker, "--server-url", f"ws://127.0.0.1:{args.port}/ws/v1/workers", "--heartbeat-interval", "1", "--log-level", "INFO"], stdout=worker_log, stderr=subprocess.STDOUT)
    line: dict = {"label": args.label, "cascor_root": root.name, "selection": args.selection, "learning_rate": args.learning_rate, "input_scale": args.input_scale}
    try:
        registry = app.state.worker_registry
        deadline = time.monotonic() + 90
        while registry.worker_count == 0:
            if time.monotonic() > deadline or worker.poll() is not None:
                line["error"] = f"the worker never registered (exit {worker.poll()})"
                print(json.dumps(line))
                return 1
            time.sleep(0.2)
        line["advertised"] = registry.get_all_workers()[0].capabilities.get("candidate_weight_selection", "<absent>")

        settings = dict(input_size=4, output_size=1, random_seed=7, candidate_pool_size=4, candidate_epochs=args.epochs, candidate_learning_rate=args.learning_rate, output_epochs=3, max_hidden_units=2, patience=1)
        if args.selection != "none":
            settings["candidate_weight_selection"] = args.selection
        net = CascadeCorrelationNetwork(config=CascadeCorrelationConfig(**settings))
        net.set_worker_coordinator(app.state.worker_coordinator)
        generator = torch.Generator().manual_seed(11)
        x = args.input_scale * torch.randn(64, 4, generator=generator)
        y = (x[:, :1] * x[:, 1:2] > 0).float()
        residual_error = torch.randn(64, 1, generator=generator)
        tasks = net._generate_candidate_tasks(x, y, residual_error)

        local = _arrays(net._execute_sequential_training(tasks))
        direct = _arrays(net._dispatch_to_remote_workers(tasks, x, y, residual_error))

        received_before = worker_log_path.read_text().count("Received task")
        gated = _arrays(net._execute_candidate_training(tasks, 1, candidate_input=x, y=y, residual_error=residual_error))
        time.sleep(0.5)
        line["gated_remote_tasks"] = worker_log_path.read_text().count("Received task") - received_before

        line.update(
            tasks=len(tasks),
            local=len(local),
            direct_accepted=len(direct),
            gated=len(gated),
            direct_vs_local=_compare(direct, local),
            gated_vs_local=_compare(gated, local),
            local_correlations=[round(local[c][2], 6) for c in sorted(local)],
            local_max_abs_weight=round(max(float(np.max(np.abs(local[c][0]))) for c in local), 3),
        )
        if args.selection != "none":
            other = "last" if args.selection == "best" else "best"
            other_tasks = [(i, data, {**inputs, "candidate_weight_selection": other} if isinstance(inputs, dict) else (*inputs[:8], other)) for i, data, inputs in tasks]
            other_local = _arrays(net._execute_sequential_training(other_tasks))
            line[f"local_vs_local_{other}"] = _compare(local, other_local)

        np.savez(args.out, **{f"{kind}_{c}_{part}": arrs[c][k] for kind, arrs in (("local", local), ("direct", direct)) for c in arrs for k, part in enumerate(("weights", "bias", "corr"))})
    finally:
        worker.terminate()
        try:
            worker.wait(timeout=15)
        except subprocess.TimeoutExpired:
            worker.kill()
        worker_log.close()
        server.should_exit = True
    print(json.dumps(line), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
