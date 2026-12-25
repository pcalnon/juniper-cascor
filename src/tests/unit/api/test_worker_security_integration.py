"""Tests for CR-009: worker security module integration via feature flags.

Verifies:
- Settings flags default to False (zero behavior change)
- When enabled, modules are instantiated and attached to app.state
- Rate limiter rejects connections when rate-limited
- Audit logger records events on registration/deregistration
- Worker metrics track registration/deregistration
- Anomaly detector is wired into the coordinator
"""

import pytest
from fastapi.testclient import TestClient
from juniper_service_core.workers import AnomalyDetector
from starlette.websockets import WebSocketDisconnect

from api.app import create_app
from api.settings import Settings
from api.workers.audit import AuditEventType, AuditLogger, WorkerMetrics
from api.workers.security import ConnectionRateLimiter

pytestmark = pytest.mark.unit


def _connect(client: TestClient):
    # tests/conftest.py gives every test WebSocket a browser Origin, which the worker endpoint refuses (4003). A
    # juniper-cascor-worker sends none; an empty one is read as none.
    return client.websocket_connect("/ws/v1/workers", headers={"origin": ""})


def _register(ws) -> str:
    assert ws.receive_json()["type"] == "connection_established"
    ws.send_json({"type": "register", "worker_id": "w1", "capabilities": {"cpu_cores": 4}})
    ack = ws.receive_json()
    assert ack["type"] == "registration_ack"
    return ack["worker_id"]


# ---------------------------------------------------------------------------
# Settings defaults
# ---------------------------------------------------------------------------


class TestWorkerSecuritySettingsDefaults:
    """All worker security feature flags default to False."""

    def test_worker_rate_limit_disabled_by_default(self):
        settings = Settings()
        assert settings.worker_rate_limit_enabled is False

    def test_worker_rate_limit_connections_per_minute_default(self):
        settings = Settings()
        assert settings.worker_rate_limit_connections_per_minute == 10

    def test_worker_rate_limit_burst_size_default(self):
        settings = Settings()
        assert settings.worker_rate_limit_burst_size == 3

    def test_worker_anomaly_detection_disabled_by_default(self):
        settings = Settings()
        assert settings.worker_anomaly_detection_enabled is False

    def test_worker_anomaly_min_training_time_default(self):
        settings = Settings()
        assert settings.worker_anomaly_min_training_time == 0.1

    def test_worker_anomaly_perfect_corr_threshold_default(self):
        settings = Settings()
        assert settings.worker_anomaly_perfect_corr_threshold == 0.999

    def test_worker_audit_logging_disabled_by_default(self):
        settings = Settings()
        assert settings.worker_audit_logging_enabled is False

    def test_worker_metrics_disabled_by_default(self):
        settings = Settings()
        assert settings.worker_metrics_enabled is False


class TestWorkerSecuritySettingsEnvOverride:
    """Feature flags can be enabled via environment variables."""

    def test_enable_rate_limit_via_env(self, monkeypatch):
        monkeypatch.setenv("JUNIPER_CASCOR_WORKER_RATE_LIMIT_ENABLED", "true")
        monkeypatch.setenv("JUNIPER_CASCOR_WORKER_RATE_LIMIT_CONNECTIONS_PER_MINUTE", "20")
        monkeypatch.setenv("JUNIPER_CASCOR_WORKER_RATE_LIMIT_BURST_SIZE", "5")
        settings = Settings()
        assert settings.worker_rate_limit_enabled is True
        assert settings.worker_rate_limit_connections_per_minute == 20
        assert settings.worker_rate_limit_burst_size == 5

    def test_enable_anomaly_detection_via_env(self, monkeypatch):
        monkeypatch.setenv("JUNIPER_CASCOR_WORKER_ANOMALY_DETECTION_ENABLED", "true")
        monkeypatch.setenv("JUNIPER_CASCOR_WORKER_ANOMALY_MIN_TRAINING_TIME", "0.5")
        monkeypatch.setenv("JUNIPER_CASCOR_WORKER_ANOMALY_PERFECT_CORR_THRESHOLD", "0.99")
        settings = Settings()
        assert settings.worker_anomaly_detection_enabled is True
        assert settings.worker_anomaly_min_training_time == 0.5
        assert settings.worker_anomaly_perfect_corr_threshold == 0.99

    def test_enable_audit_logging_via_env(self, monkeypatch):
        monkeypatch.setenv("JUNIPER_CASCOR_WORKER_AUDIT_LOGGING_ENABLED", "true")
        settings = Settings()
        assert settings.worker_audit_logging_enabled is True

    def test_enable_worker_metrics_via_env(self, monkeypatch):
        monkeypatch.setenv("JUNIPER_CASCOR_WORKER_METRICS_ENABLED", "true")
        settings = Settings()
        assert settings.worker_metrics_enabled is True


# ---------------------------------------------------------------------------
# App startup initialization
# ---------------------------------------------------------------------------


class TestAppStartupInitialization:
    """When feature flags are enabled, modules are created during lifespan."""

    def test_lifespan_creates_rate_limiter_when_enabled(self):
        """Rate limiter is attached to app.state when flag is enabled."""
        from api.app import create_app

        settings = Settings(
            auto_start=False,
            worker_rate_limit_enabled=True,
            worker_rate_limit_connections_per_minute=15,
            worker_rate_limit_burst_size=5,
        )
        app = create_app(settings)
        # app.state is set during create_app; lifespan sets the modules
        # We need to check during lifespan, so use TestClient
        from fastapi.testclient import TestClient

        with TestClient(app):
            assert hasattr(app.state, "worker_rate_limiter")
            assert isinstance(app.state.worker_rate_limiter, ConnectionRateLimiter)

    def test_lifespan_creates_anomaly_detector_when_enabled(self):
        """Anomaly detector is attached to app.state and coordinator when flag is enabled."""
        from api.app import create_app

        settings = Settings(
            auto_start=False,
            worker_anomaly_detection_enabled=True,
        )
        app = create_app(settings)
        from fastapi.testclient import TestClient

        with TestClient(app):
            assert hasattr(app.state, "anomaly_detector")
            # Also check coordinator has the reference. The detector is service-core's, which takes the correlation
            # as ``score`` (migration plan row 16).
            assert isinstance(app.state.anomaly_detector, AnomalyDetector)
            assert app.state.worker_coordinator._anomaly_detector is app.state.anomaly_detector

    def test_lifespan_creates_audit_logger_when_enabled(self):
        """Audit logger is attached to app.state when flag is enabled."""
        from api.app import create_app

        settings = Settings(
            auto_start=False,
            worker_audit_logging_enabled=True,
        )
        app = create_app(settings)
        from fastapi.testclient import TestClient

        with TestClient(app):
            assert hasattr(app.state, "audit_logger")
            assert isinstance(app.state.audit_logger, AuditLogger)

    def test_lifespan_creates_worker_metrics_when_enabled(self):
        """Worker metrics is attached to app.state when flag is enabled."""
        from api.app import create_app

        settings = Settings(
            auto_start=False,
            worker_metrics_enabled=True,
        )
        app = create_app(settings)
        from fastapi.testclient import TestClient

        with TestClient(app):
            assert hasattr(app.state, "worker_metrics")
            assert isinstance(app.state.worker_metrics, WorkerMetrics)

    def test_lifespan_skips_modules_when_all_disabled(self):
        """No security modules are created when all flags are False."""
        from api.app import create_app

        settings = Settings(auto_start=False)
        app = create_app(settings)
        from fastapi.testclient import TestClient

        with TestClient(app):
            assert not hasattr(app.state, "worker_rate_limiter")
            assert not hasattr(app.state, "anomaly_detector")
            assert not hasattr(app.state, "audit_logger")
            assert not hasattr(app.state, "worker_metrics")


# ---------------------------------------------------------------------------
# Rate limiter integration in worker_stream
# ---------------------------------------------------------------------------


class TestSessionIntegration:
    """cascor's rate limiter, audit logger and worker metrics, read from ``app.state`` by juniper-service-core's
    worker stream, which serves ``/ws/v1/workers`` since stage 5 of the worker-pool migration."""

    def test_the_rate_limiter_refuses_a_connection_past_its_burst(self):
        # The stream asks app.state.worker_rate_limiter before it accepts; one connection a minute leaves at most the
        # burst to be accepted, so the third attempt at the latest is refused with 4029.
        settings = Settings(auto_start=False, worker_rate_limit_enabled=True, worker_rate_limit_connections_per_minute=1, worker_rate_limit_burst_size=2)
        codes = []
        with TestClient(create_app(settings)) as client:
            for _ in range(3):
                try:
                    with _connect(client) as ws:
                        _register(ws)
                    codes.append(None)
                except WebSocketDisconnect as refused:
                    codes.append(refused.code)
        assert codes[-1] == 4029

    def test_the_audit_logger_records_a_session(self):
        with TestClient(create_app(Settings(auto_start=False, worker_audit_logging_enabled=True))) as client:
            with _connect(client) as ws:
                _register(ws)
            counts = client.app.state.audit_logger.get_counts()
        assert (counts.get(AuditEventType.WORKER_REGISTER), counts.get(AuditEventType.WORKER_DEREGISTER)) == (1, 1)

    def test_worker_metrics_record_a_session(self):
        with TestClient(create_app(Settings(auto_start=False, worker_metrics_enabled=True))) as client:
            with _connect(client) as ws:
                worker_id = _register(ws)
                assert client.app.state.worker_metrics.get_worker_metrics(worker_id)["deregistered_at"] is None
            assert client.app.state.worker_metrics.get_worker_metrics(worker_id)["deregistered_at"] is not None
