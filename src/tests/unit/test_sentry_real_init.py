#!/usr/bin/env python
"""Both of cascor's Sentry init sites initialize the real ``sentry_sdk`` on the installed pair.

R15 of juniper-ml's R-OBS-SC-2 follow-ups. cascor initializes Sentry in two places, and both call
``api.observability.configure_sentry``, which calls juniper-observability's, which calls the real
``sentry_sdk.init``:

- the service: ``api/app.py``'s lifespan, however the service starts (``src/server.py``, which the
  Dockerfile runs, or ``uvicorn api.app:create_app --factory``);
- the direct CLI: ``src/main.py``'s bootstrap, at import time, when ``JUNIPER_CASCOR_SENTRY_DSN``
  is set.

The other Sentry tests mock ``sentry_sdk.init`` or replace ``sentry_sdk`` with a stand-in, so they
check which options are passed but cannot see the SDK refuse one. Once a DSN is set, these pairs
raise ``TypeError`` at startup:

- juniper-observability 0.4.3 or older, on any sentry-sdk: its ``configure_sentry`` has no
  profiling arguments, which the wrapper passes;
- juniper-observability 0.4.4 on sentry-sdk below 2.35.0: ``Unknown option 'enable_logs'``.

The floors in ``pyproject.toml`` (``juniper-observability>=0.4.4``, ``sentry-sdk>=2.35.0,<4``)
keep both out. This test runs the real init, so it fails on each. It also checks the options the
client was left with: cascor's traces rate and its profiling options, from both sites.

Each case runs in a child interpreter: ``sentry_sdk.init`` installs its integrations for the whole
process (FastAPI's and Starlette's patch those classes, which every later test in the session would
inherit), and the bootstrap runs only when ``main`` is first imported. The child starts in
``src/``, so it imports this checkout's modules; the report names the files it imported, and the
test checks them. The DSN names port 9 on the loopback address, where nothing listens, so anything
the SDK sends is refused and reaches no Sentry project. Every DSN variable but the one under test is
blank in the child, so nothing in the developer's environment, nor a ``.env`` that ``main``'s
``load_dotenv`` reads (it does not override a set variable), can point it at a real one.
``SENTRY_AGENT_HINTS=0`` stops sentry-sdk 2.77.0 and 3.0.1 printing their setup advice when a
coding agent runs the suite.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_DSN = "http://public@127.0.0.1:9/1"
_DSN_VARIABLES = (
    "SENTRY_DSN",
    "SENTRY_SDK_DSN",
    "JUNIPER_CASCOR_SENTRY_DSN",
    "JUNIPER_DATA_SENTRY_DSN",
    "JUNIPER_CANOPY_SENTRY_DSN",
    "CANOPY_SENTRY_DSN",
)
_REPORT_MARKER = "SENTRY-INIT-REPORT "
_SRC_DIR = Path(__file__).resolve().parents[2]

# What the client was left with, printed on one line that starts with the marker.
_REPORT = (
    f"MARKER = {_REPORT_MARKER!r}\n"
    + """
def report(expected_release, modules):
    client = sentry_sdk.get_client()
    options = client.options
    print(MARKER + json.dumps({
        "active": client.is_active(),
        "dsn": options.get("dsn"),
        "release": options.get("release"),
        "expected_release": expected_release,
        "traces_sample_rate": options.get("traces_sample_rate"),
        "profile_session_sample_rate": options.get("profile_session_sample_rate"),
        "profile_lifecycle": options.get("profile_lifecycle"),
        "sentry_sdk": sentry_sdk.VERSION,
        "files": [module.__file__ for module in modules],
    }), flush=True)
    client.close(timeout=0)
"""
)

# The service: starts the app as the service does (``create_app`` and its lifespan), with a DSN set.
# A loopback host, ``auto_start=False`` and ``require_auth=False`` keep the developer's exported
# settings from failing the bind-attestation and auth-posture checks, which this test is not about.
_SERVICE_CHILD = (
    """
import json
import sys

import sentry_sdk
from fastapi.testclient import TestClient

import api.app
import api.observability
from api.settings import Settings
"""
    + _REPORT
    + """
settings = Settings(sentry_dsn=sys.argv[1], host="127.0.0.1", auto_start=False, require_auth=False)
with TestClient(api.app.create_app(settings)):
    report("juniper-cascor@" + api.app._API_VERSION, [api.app, api.observability])
"""
)

# The CLI: imports ``main`` with JUNIPER_CASCOR_SENTRY_DSN set, which runs the bootstrap. The release
# expected is the service's, so the two sites must report the same one.
_CLI_CHILD = (
    """
import json
import sys

import sentry_sdk

import main

import api.app
"""
    + _REPORT
    + """
report("juniper-cascor@" + api.app._API_VERSION, [main, sys.modules["api.observability"]])
"""
)


@pytest.mark.skipif(importlib.util.find_spec("sentry_sdk") is None, reason="sentry-sdk is not installed (the observability extra)")
@pytest.mark.parametrize("site", ["service", "cli"])
def test_sentry_init_site_initializes_the_installed_sentry_sdk(site: str, tmp_path: Path) -> None:
    env = {**os.environ, **dict.fromkeys(_DSN_VARIABLES, ""), "SENTRY_AGENT_HINTS": "0", "JUNIPER_CASCOR_LOG_DIR": str(tmp_path / "logs")}
    if site == "service":
        argv = [sys.executable, "-c", _SERVICE_CHILD, _DSN]
    else:
        env["JUNIPER_CASCOR_SENTRY_DSN"] = _DSN
        argv = [sys.executable, "-c", _CLI_CHILD]
    proc = subprocess.run(argv, cwd=_SRC_DIR, env=env, capture_output=True, text=True, timeout=50, check=False)  # nosec B603 -- fixed interpreter, generated code, no user input
    assert proc.returncode == 0, f"the {site} did not initialize sentry-sdk (exit {proc.returncode}); the child's stderr ends:\n{proc.stderr[-4000:]}"
    reports = [line.removeprefix(_REPORT_MARKER) for line in proc.stdout.splitlines() if line.startswith(_REPORT_MARKER)]
    assert len(reports) == 1, f"expected one report line, got stdout:\n{proc.stdout[-4000:]}"
    report = json.loads(reports[0])
    assert all(Path(path).resolve().is_relative_to(_SRC_DIR) for path in report["files"]), f"the child imported another checkout: {report}"
    assert report["active"] is True, report
    assert report["dsn"] == _DSN, report
    assert report["release"] == report["expected_release"], report
    assert report["traces_sample_rate"] == 1.0, report
    assert report["profile_session_sample_rate"] == 1.0, report
    assert report["profile_lifecycle"] == "trace", report
