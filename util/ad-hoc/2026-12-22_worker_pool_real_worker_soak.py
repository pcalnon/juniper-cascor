#!/usr/bin/env python3
"""Soak: real juniper-cascor-workers carry many candidate-training rounds, with mid-round kills, on either pool.

Project: juniper-cascor
Sub-Project: ad-hoc tooling
Author: Paul Calnon
Created: 2026-12-22
Status: ad-hoc — investigation (stage 4 acceptance of the worker-pool migration)
Retire when: stage 5 of the migration deletes cascor's own pool, so there is one pool left to run against.
Related: util/ad-hoc/2026-12-22_worker_pool_real_worker_e2e.py (stage 3's two-round version)

Stage 4 of juniper-ml's ``notes/JUNIPER_2026-12-19_JUNIPER-ECOSYSTEM_CASCOR-WORKER-POOL-MIGRATION-PLAN.md`` asks
for "a soak with real workers". The script serves cascor's app over real TCP (uvicorn, in a thread), starts
``--workers`` copies of the installed ``juniper-cascor-worker`` against ``/ws/v1/workers``, and drives ``--rounds``
rounds through the cascade's own call site, ``CascadeCorrelationNetwork._dispatch_to_remote_workers``. On every
``--kill-every``-th round, once that round has a task in flight on a worker, the worker holding it is SIGKILLed and a
new one is started in its place, so the pool must requeue the task and the round still complete.

Each round is one JSON line in ``tmp/worker-pool-soak/<pool>.jsonl`` (also printed). Exit 0 only when every task of
every round came back trained. ``--compare`` reads both pools' files and reports whether each round's per-candidate
correlations match: the rounds are seeded the same, so the pools should train the same candidates.

Usage (from the checkout root, in an environment with juniper-service-core 0.8.x and torch; the worker may live in
another environment, whose interpreter ``--worker-python`` names):
    python util/ad-hoc/2026-12-22_worker_pool_real_worker_soak.py --pool shared --worker-python tmp/venv-worker061/bin/python
    python util/ad-hoc/2026-12-22_worker_pool_real_worker_soak.py --compare
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tmp" / "worker-pool-soak"

# juniper-cascor-worker 0.6.1 serves a health endpoint on 127.0.0.1:8210, and its CLI builds WorkerConfig without
# reading JUNIPER_CASCOR_WORKER_HEALTH_PORT, so two workers on one host collide. The shim sets each worker's port on
# its config before the agent starts, then runs the worker's own CLI.
WORKER_SHIM = """
import os, sys
import juniper_cascor_worker.worker as w
_init = w.CascorWorkerAgent.__init__
def _init_with_port(self, config, *a, **k):
    config.health_port = int(os.environ["SOAK_WORKER_HEALTH_PORT"])
    _init(self, config, *a, **k)
w.CascorWorkerAgent.__init__ = _init_with_port
from juniper_cascor_worker.cli import main
sys.argv[0] = "juniper-cascor-worker"
sys.exit(main())
"""


def compare() -> int:
    rows = {pool: [json.loads(line) for line in (OUT / f"{pool}.jsonl").read_text().splitlines()] for pool in ("own", "shared")}
    differ = [a["round"] for a, b in zip(rows["own"], rows["shared"]) if a["correlations"] != b["correlations"]]
    summary = {pool: {"rounds": len(r), "all_trained": all(x["trained"] == x["tasks"] for x in r), "kills": sum(x["killed"] for x in r), "seconds_total": round(sum(x["seconds"] for x in r), 1)} for pool, r in rows.items()}
    print(json.dumps({"summary": summary, "rounds_compared": min(map(len, rows.values())), "rounds_whose_correlations_differ": differ}))
    return 0 if not differ and all(s["all_trained"] for s in summary.values()) else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", choices=["own", "shared"])
    parser.add_argument("--port", type=int, default=18292)
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--kill-every", type=int, default=5, help="kill and restart a busy worker on every Nth round (0: never)")
    parser.add_argument("--worker-python", default=sys.executable, help="the interpreter juniper-cascor-worker is installed in")
    parser.add_argument("--compare", action="store_true", help="compare tmp/worker-pool-soak/own.jsonl with shared.jsonl")
    args = parser.parse_args()
    if args.compare:
        return compare()
    if args.pool is None:
        parser.error("--pool is required unless --compare")

    sys.path.insert(0, str(ROOT / "src"))
    import torch
    import uvicorn

    from api.app import create_app
    from api.settings import Settings
    from cascade_correlation.cascade_correlation import CascadeCorrelationNetwork
    from cascade_correlation.cascade_correlation_config.cascade_correlation_config import CascadeCorrelationConfig

    OUT.mkdir(parents=True, exist_ok=True)
    app = create_app(Settings(auto_start=False, host="127.0.0.1", port=args.port, remote_workers_pool=args.pool))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)

    worker_log = open(OUT / f"workers-{args.pool}.log", "w")

    def start_worker(slot: int) -> subprocess.Popen:
        cmd = [args.worker_python, "-c", WORKER_SHIM, "--server-url", f"ws://127.0.0.1:{args.port}/ws/v1/workers", "--heartbeat-interval", "1"]
        env = {**os.environ, "SOAK_WORKER_HEALTH_PORT": str(args.port + 100 + slot)}
        return subprocess.Popen(cmd, stdout=worker_log, stderr=subprocess.STDOUT, env=env)

    workers = [start_worker(slot) for slot in range(args.workers)]
    registry = app.state.worker_registry
    coordinator = app.state.worker_coordinator

    def busy_worker_count() -> int:
        return sum(1 for w in registry.get_all_workers() if w.active_task_id is not None)

    def wait_for(n: int, timeout: float = 60) -> bool:
        deadline = time.monotonic() + timeout
        while registry.worker_count < n:
            if time.monotonic() > deadline:
                return False
            time.sleep(0.1)
        return True

    results_file = open(OUT / f"{args.pool}.jsonl", "w")
    ok = True
    try:
        if not wait_for(args.workers):
            print(json.dumps({"pool": args.pool, "error": "workers never registered", "exits": [w.poll() for w in workers]}))
            return 1
        net = CascadeCorrelationNetwork(config=CascadeCorrelationConfig(input_size=2, output_size=1, random_seed=7, candidate_pool_size=8, candidate_epochs=60, output_epochs=3, max_hidden_units=2, patience=1))
        net.set_worker_coordinator(coordinator)
        torch.manual_seed(7)
        x = torch.randn(64, 2)
        y = (x[:, :1] * x[:, 1:] > 0).float()
        for round_no in range(1, args.rounds + 1):
            residual_error = y - torch.rand(64, 1)
            tasks = net._generate_candidate_tasks(x, y, residual_error)
            kill = {"done": False}
            if args.kill_every and round_no % args.kill_every == 0:

                def killer(kill=kill) -> None:
                    deadline = time.monotonic() + 30
                    while busy_worker_count() == 0 and time.monotonic() < deadline:
                        time.sleep(0.005)
                    if busy_worker_count() == 0:
                        return
                    # Which process holds which registry entry is not tracked, so kill the first live one: with more
                    # tasks than workers (8 against 2), every worker holds a task once the round is dispatched.
                    victim = next(i for i, w in enumerate(workers) if w.poll() is None)
                    workers[victim].send_signal(signal.SIGKILL)
                    workers[victim].wait()
                    workers[victim] = start_worker(victim)
                    kill["done"] = True

                threading.Thread(target=killer, daemon=True).start()
            started = time.monotonic()
            results = net._dispatch_to_remote_workers(tasks, x, y, residual_error)
            trained = [r for r in results if r.success and r.candidate is not None and r.candidate.weights.shape == (2,) and r.norm_output is not None]
            by_id = {r.candidate_id: round(float(r.correlation), 6) for r in results}
            line = {
                "pool": args.pool,
                "round": round_no,
                "tasks": len(tasks),
                "results": len(results),
                "trained": len(trained),
                "killed": kill["done"],
                "correlations": [by_id.get(t[1][0]) for t in tasks],
                "seconds": round(time.monotonic() - started, 2),
                "workers_registered": registry.worker_count,
            }
            print(json.dumps(line), flush=True)
            results_file.write(json.dumps(line) + "\n")
            results_file.flush()
            ok = ok and len(trained) == len(tasks) == len(results) and sorted(by_id) == sorted(t[1][0] for t in tasks)
            # A restarted worker should be back before the next round, so every round starts with the full pool.
            wait_for(args.workers, timeout=30)
    finally:
        for w in workers:
            w.terminate()
        for w in workers:
            try:
                w.wait(timeout=15)
            except subprocess.TimeoutExpired:
                w.kill()
        worker_log.close()
        results_file.close()
        server.should_exit = True
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
