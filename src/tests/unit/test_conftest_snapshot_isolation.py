#!/usr/bin/env python
"""The test suite must not write snapshots into the shared archive.

``train_output_layer`` calls ``create_snapshot()`` unconditionally, so any test that
trains an output layer writes a real ``.h5``. With no override that lands in
``<repo>/cascor-snapshots`` -- the project asset store holding ~27.9k research
artifacts. Measured 2026-08-21 before the fix: running ``tests/unit/test_p1_fixes.py``
alone added one file there.

Test exhaust accumulating in the asset store is precisely what makes "which of these
snapshots matter?" hard to answer, which is the question D-C provenance and the §6.2
index exist to fix. Cheaper not to create the problem.

The redirect lives in ``conftest.py`` and must run BEFORE the first cascor import,
because the model tier binds ``JUNIPER_CASCOR_SNAPSHOTS_DIR`` at IMPORT time. That
ordering is the fragile part, so it is pinned here directly.
"""

import os
import subprocess  # nosec B404 - runs a child pytest with a fixed argv, never a shell
import sys
from pathlib import Path

import pytest
import torch

from cascade_correlation.cascade_correlation import CascadeCorrelationNetwork
from cascade_correlation.cascade_correlation_config.cascade_correlation_config import CascadeCorrelationConfig

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
SHARED_ARCHIVE = REPO_ROOT / "cascor-snapshots"


class TestSnapshotRedirect:
    def test_override_is_set_for_the_session(self):
        value = os.environ.get("JUNIPER_CASCOR_SNAPSHOTS_DIR", "").strip()
        assert value, "conftest must redirect JUNIPER_CASCOR_SNAPSHOTS_DIR for the test session"

    def test_override_is_not_the_shared_archive(self):
        target = Path(os.environ["JUNIPER_CASCOR_SNAPSHOTS_DIR"]).resolve()
        assert target != SHARED_ARCHIVE.resolve(), "the test session must not write into the shared snapshot archive"

    def test_import_time_binding_took_effect(self):
        """The redirect is worthless if it lands after the constant is bound.

        ``constants_hdf5`` resolves the env var at import time, so a redirect set in
        ``pytest_configure`` would leave this pointing at the shared root while the
        env var says otherwise -- passing the two checks above and still leaking.
        """
        from cascor_constants.constants_hdf5.constants_hdf5 import _HDF5_PROJECT_SNAPSHOTS_DIR

        assert Path(_HDF5_PROJECT_SNAPSHOTS_DIR).resolve() != SHARED_ARCHIVE.resolve(), "the model tier still resolves to the shared archive — the redirect ran too late to bind"

    def test_training_writes_no_file_into_the_shared_archive(self):
        """The behavioural arm: actually train, and count.

        The three checks above are all about configuration; this one is about the
        outcome they exist to produce, and is the only one that would catch a future
        code path that snapshots somewhere other than the resolved constant.
        """
        before = len(list(SHARED_ARCHIVE.glob("*.h5"))) if SHARED_ARCHIVE.is_dir() else 0

        network = CascadeCorrelationNetwork(config=CascadeCorrelationConfig(input_size=2, output_size=2, random_seed=11))
        network.train_output_layer(torch.randn(8, 2), torch.randn(8, 2), epochs=2)

        after = len(list(SHARED_ARCHIVE.glob("*.h5"))) if SHARED_ARCHIVE.is_dir() else 0
        assert after == before, f"training added {after - before} snapshot(s) to the shared archive at {SHARED_ARCHIVE}"


def _child_session(tmp_path: Path, snapshots_dir: str | None) -> subprocess.CompletedProcess:
    """Run one quick test of this file in a child pytest that loads the real conftest, with TMPDIR at tmp_path."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "COV_CORE_", "COVERAGE_")) and k != "JUNIPER_CASCOR_SNAPSHOTS_DIR"}
    env["TMPDIR"] = str(tmp_path)
    if snapshots_dir is not None:
        env["JUNIPER_CASCOR_SNAPSHOTS_DIR"] = snapshots_dir
    target = f"{Path(__file__).resolve()}::TestSnapshotRedirect::test_override_is_set_for_the_session"
    argv = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-p", "no:xdist", "-q", target]
    return subprocess.run(argv, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=300)  # nosec B603 - fixed argv, no shell


class TestSessionSnapshotDirIsRemoved:
    """The directory conftest creates must not outlive the session.

    Nothing removed it until 2026-12-26, and sessions point TMPDIR at juniper-ml's tmp/,
    where 4,360 ``cascor-test-snapshots-*`` directories had piled up.
    """

    def test_the_created_directory_is_gone_after_the_session(self, tmp_path):
        result = _child_session(tmp_path, None)
        assert result.returncode == 0, result.stdout + result.stderr
        left = sorted(p.name for p in tmp_path.glob("cascor-test-snapshots-*"))
        assert left == [], f"the session left its snapshot directory behind: {left}"

    def test_a_directory_the_caller_chose_is_kept(self, tmp_path):
        chosen = tmp_path / "chosen-snapshots"
        chosen.mkdir()
        (chosen / "keep.h5").write_bytes(b"")
        result = _child_session(tmp_path, str(chosen))
        assert result.returncode == 0, result.stdout + result.stderr
        assert (chosen / "keep.h5").is_file(), "the session deleted a snapshot directory it did not create"


class TestConftestOrdering:
    """Anti-resurrection for the ordering constraint the fix depends on."""

    def test_redirect_precedes_the_first_cascor_import(self):
        source = (Path(__file__).resolve().parents[1] / "conftest.py").read_text()
        redirect_at = source.find("JUNIPER_CASCOR_SNAPSHOTS_DIR")
        first_cascor_import = source.find("from cascade_correlation")

        assert redirect_at != -1, "conftest no longer redirects JUNIPER_CASCOR_SNAPSHOTS_DIR"
        assert first_cascor_import != -1, "expected a cascade_correlation import in conftest"
        assert redirect_at < first_cascor_import, "the snapshot redirect must come BEFORE the first cascor import — the model tier binds the env var at import time"
