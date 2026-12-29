#!/usr/bin/env python3
"""A deployed cascor service trains the spiral at the REST API's default network settings, local or with workers.

Project: juniper-cascor
Sub-Project: ad-hoc tooling
Author: Paul Calnon
Created: 2026-12-29
Status: ad-hoc — evidence for the Overtoad's weight-bound ruling of 2026-12-29 (one shared bound of 20)
Retire when: the bound of 20 is merged and its effect has been re-measured.
Related: util/ad-hoc/2026-12-26_deployed_weight_selection_rest_e2e.py (its parent, which sets non-default settings);
util/ad-hoc/2026-12-29_weight_magnitude_probe/sitecustomize.py (records each trained candidate's largest weight)

As its parent, but ``POST /v1/network`` sends ``{}`` unless ``--candidate-learning-rate`` is given, so every network
setting is the API default, and ``POST /v1/training/start`` names only the spiral generator. The server log's
weight-magnitude warnings and refusals are counted. Logs go to ``tmp/weight-bound-service/`` (never /tmp).

Usage (from the checkout root): python util/ad-hoc/2026-12-29_weight_bound_service_spiral.py --label local --out tmp/wb/local.json [--worker W]
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]


def _call(base: str, method: str, path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{method} {path} -> {error.code}: {error.read().decode()[:400]}") from None


def _wait(predicate, timeout: float, what: str, step: float = 0.5):
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value:
            return value
        if time.monotonic() > deadline:
            raise RuntimeError(f"timed out waiting for {what}")
        time.sleep(step)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cascor-root", default=str(HERE), help="the checkout whose src/server.py is deployed")
    parser.add_argument("--worker", action="append", default=[], help="a worker console script; repeat for a fleet")
    parser.add_argument("--label", required=True)
    parser.add_argument("--port", type=int, default=18421)
    parser.add_argument("--local-processes", type=int, default=2)
    parser.add_argument("--candidate-learning-rate", type=float, default=None, help="10.0 makes the two rules end in different networks here (measured with the GPU hidden), with every weight below 10, far under the remote result check's 100")
    parser.add_argument("--epochs", type=int, default=None, help="the start's epochs; omitted means the API default")
    parser.add_argument("--train-timeout", type=float, default=900.0, help="seconds to wait for the run to end")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    root = Path(args.cascor_root).resolve()
    log_dir = HERE / "tmp" / "weight-bound-service"
    log_dir.mkdir(parents=True, exist_ok=True)
    base = f"http://127.0.0.1:{args.port}"
    env = {
        **os.environ,
        "TMPDIR": str(HERE / "tmp"),
        "JUNIPER_CASCOR_HOST": "127.0.0.1",
        "JUNIPER_CASCOR_PORT": str(args.port),
        "JUNIPER_CASCOR_SNAPSHOTS_DIR": str(log_dir / f"snapshots-{args.label}"),
        "CASCOR_NUM_PROCESSES": str(args.local_processes),
        # CandidateUnit seeds CUDA whenever a GPU is visible. A busy GPU fails candidate construction (cudaErrorDevicesUnavailable),
        # which changes the network, and these runs must not take GPU memory from other work on the host.
        "CUDA_VISIBLE_DEVICES": "",
    }
    server_log_path = log_dir / f"server-{args.label}.log"
    server_log = open(server_log_path, "w")
    server = subprocess.Popen([sys.executable, "server.py"], cwd=root / "src", env=env, stdout=server_log, stderr=subprocess.STDOUT)
    workers, worker_logs = [], []
    line: dict = {"label": args.label, "workers": [Path(w).parent.parent.name for w in args.worker]}
    try:
        _wait(lambda: _probe(base), 90, "the service to answer /v1/health")
        for k, script in enumerate(args.worker):
            path = log_dir / f"worker-{args.label}-{k}.log"
            worker_logs.append(path)
            # The worker inherits its own descriptor for the log, so this process closes its copy once the worker starts.
            with open(path, "w") as log:
                workers.append(subprocess.Popen([script, "--server-url", f"ws://127.0.0.1:{args.port}/ws/v1/workers", "--heartbeat-interval", "1", "--log-level", "INFO"], stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "TMPDIR": str(HERE / "tmp"), "CUDA_VISIBLE_DEVICES": "", "JUNIPER_CASCOR_WORKER_HEALTH_PORT": str(args.port + 100 + k)}))
        if args.worker:
            listed = _wait(lambda: _registered(base, len(args.worker)), 120, f"{len(args.worker)} workers to register")
            line["advertised"] = sorted(json.dumps(w.get("capabilities", {}).get("candidate_weight_selection", "<absent>")) for w in listed)

        network = {} if args.candidate_learning_rate is None else {"candidate_learning_rate": args.candidate_learning_rate}
        _call(base, "POST", "/v1/network", network)
        start = {"dataset": {"source": "generator", "generator": "spiral", "params": {"n": 100}}}
        if args.epochs is not None:
            start["epochs"] = args.epochs
        _call(base, "POST", "/v1/training/start", start)
        started = time.monotonic()
        final = _wait(lambda: _ended(base), args.train_timeout, "the training run to end", step=1.0)
        line["status"] = final["state_machine"]["status"]
        line["seconds"] = round(time.monotonic() - started, 1)
        line["hidden_units"] = final["training_state"].get("current_hidden_units", final["monitor"].get("current_hidden_units"))
        line["candidates_trained"] = final["training_state"]["candidates_trained"]
        line["params"] = _call(base, "GET", "/v1/training/params")["data"]
        line["applied_selection"] = _call(base, "GET", "/v1/training/params")["data"].get("candidate_weight_selection", "<absent>")
        topology = _call(base, "GET", "/v1/network/topology")["data"]
        line["hidden_units"] = len(topology["hidden_units"])
        stats = _call(base, "GET", "/v1/workers/stats")["data"]
        line["remote_tasks_completed"] = stats["total_tasks_completed"]
        line["remote_tasks_failed"] = stats["total_tasks_failed"]
        line["tasks_received_per_worker"] = [p.read_text().count("Received task") for p in worker_logs]
        text = server_log_path.read_text()
        line["server_log"] = {
            "gate_kept_local": text.count("is not honored by"),
            "result_refused": text.count("Discarding remote result for candidate_id"),
            "local_elevated": text.count("is elevated"),
            "local_refused": text.count("exceeds limit"),
            "remote_too_large": text.count("Weight magnitude too large"),
            "local_invalid_discarded": text.count("Discarding invalid training result"),
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"line": line, "topology": topology}, indent=1))
    finally:
        for w in workers:
            w.terminate()
        for w in workers:
            try:
                w.wait(timeout=15)
            except subprocess.TimeoutExpired:
                w.kill()
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
        server_log.close()
    print(json.dumps(line), flush=True)
    return 0 if line.get("status") == "COMPLETED" else 1


def _probe(base: str) -> bool:
    try:
        return _call(base, "GET", "/v1/health").get("status") == "ok"
    except Exception:
        return False


def _registered(base: str, count: int):
    data = _call(base, "GET", "/v1/workers")["data"]
    listed = data.get("workers", data) if isinstance(data, dict) else data
    return listed if len(listed) >= count else None


def _ended(base: str):
    """The status once the run has ended: COMPLETED or FAILED with the monitor idle, on two polls a second apart.

    A fresh service is STOPPED until the start, so STOPPED is not an end state here. A run that adds no unit ends with
    ``candidates_trained`` at 0, so that count is not a condition."""

    def once():
        data = _call(base, "GET", "/v1/training/status")["data"]
        return data if data["state_machine"]["status"] in ("COMPLETED", "FAILED") and not data["monitor"]["is_training"] else None

    if once() is None:
        return None
    time.sleep(1.0)
    return once()


if __name__ == "__main__":
    sys.exit(main())
