#!/usr/bin/env python3
"""A real juniper-cascor-worker runs remote candidate-training rounds against either worker pool.

Project: juniper-cascor
Sub-Project: ad-hoc tooling
Author: Paul Calnon
Created: 2026-12-22
Status: ad-hoc — investigation (stage 3 acceptance of the worker-pool migration)
Retire when: stage 5 of the migration deletes cascor's own pool, so there is one pool left to run against.
Related: src/api/workers/shared_pool.py; src/tests/unit/api/test_worker_pool_switch.py

Stage 3 of juniper-ml's ``notes/JUNIPER_2026-12-19_JUNIPER-ECOSYSTEM_CASCOR-WORKER-POOL-MIGRATION-PLAN.md``
asks for this under both values of ``JUNIPER_CASCOR_REMOTE_WORKERS_POOL``. The script serves cascor's app
over real TCP (uvicorn, in a thread), starts the installed ``juniper-cascor-worker`` as a subprocess against
``/ws/v1/workers``, and drives two rounds through the cascade's own call site,
``CascadeCorrelationNetwork._dispatch_to_remote_workers``. It prints one JSON line per round and exits 0 only
when every task of every round came back trained from the worker.

Usage (from the checkout root, in an environment with juniper-service-core 0.8.x, torch and the worker):
    python util/ad-hoc/2026-12-22_worker_pool_real_worker_e2e.py --pool shared --port 18291
Logs go to ``tmp/worker-pool-e2e/`` (never /tmp).
"""

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import uvicorn  # noqa: E402

from api.app import create_app  # noqa: E402
from api.settings import Settings  # noqa: E402
from cascade_correlation.cascade_correlation import CascadeCorrelationNetwork  # noqa: E402
from cascade_correlation.cascade_correlation_config.cascade_correlation_config import CascadeCorrelationConfig  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", choices=["own", "shared"], required=True)
    parser.add_argument("--port", type=int, default=18291)
    parser.add_argument("--worker", default="juniper-cascor-worker", help="the worker's console script")
    args = parser.parse_args()

    log_dir = ROOT / "tmp" / "worker-pool-e2e"
    log_dir.mkdir(parents=True, exist_ok=True)

    app = create_app(Settings(auto_start=False, host="127.0.0.1", port=args.port, remote_workers_pool=args.pool))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)

    worker_log = open(log_dir / f"worker-{args.pool}.log", "w")
    worker = subprocess.Popen(
        [args.worker, "--server-url", f"ws://127.0.0.1:{args.port}/ws/v1/workers", "--cascor-path", str(ROOT / "src"), "--heartbeat-interval", "1"],
        stdout=worker_log,
        stderr=subprocess.STDOUT,
    )
    ok = True
    try:
        registry = app.state.worker_registry
        deadline = time.monotonic() + 60
        while registry.worker_count == 0:
            if time.monotonic() > deadline or worker.poll() is not None:
                print(json.dumps({"pool": args.pool, "error": "the worker never registered", "worker_exit": worker.poll()}))
                return 1
            time.sleep(0.2)

        net = CascadeCorrelationNetwork(config=CascadeCorrelationConfig(input_size=2, output_size=1, random_seed=7, candidate_pool_size=3, candidate_epochs=5, output_epochs=3, max_hidden_units=2, patience=1))
        net.set_worker_coordinator(app.state.worker_coordinator)
        torch.manual_seed(7)
        x = torch.randn(32, 2)
        y = (x[:, :1] * x[:, 1:] > 0).float()
        for round_no in (1, 2):
            residual_error = y - torch.rand(32, 1)
            tasks = net._generate_candidate_tasks(x, y, residual_error)
            started = time.monotonic()
            results = net._dispatch_to_remote_workers(tasks, x, y, residual_error)
            trained = [r for r in results if r.success and r.candidate is not None and r.candidate.weights.shape == (2,) and r.norm_output is not None]
            line = {
                "pool": args.pool,
                "round": round_no,
                "tasks": len(tasks),
                "results": len(results),
                "trained": len(trained),
                "candidate_ids": sorted(r.candidate_id for r in results),
                "correlations": [round(float(r.correlation), 4) for r in results],
                "seconds": round(time.monotonic() - started, 2),
            }
            print(json.dumps(line), flush=True)
            ok = ok and len(trained) == len(tasks) == len(results) and line["candidate_ids"] == sorted(t[1][0] for t in tasks)
    finally:
        worker.terminate()
        try:
            worker.wait(timeout=15)
        except subprocess.TimeoutExpired:
            worker.kill()
        worker_log.close()
        server.should_exit = True
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
