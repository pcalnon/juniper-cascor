"""Security hardening for the WebSocket worker subsystem.

Phase 4 components:
- mTLS enforcement for worker WebSocket connections
- JWT token lifecycle with rotation support
- Connection rate limiting per IP/worker

Anomaly detection is juniper-service-core's ``AnomalyDetector`` (wired in ``api.app``).
"""

import logging
import ssl
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from cascor_constants.constants_api import _PROJECT_API_RATE_LIMITER_CLEANUP_INTERVAL, _PROJECT_API_TLS_MIN_VERSION_DEFAULT

logger = logging.getLogger("juniper_cascor.api.workers.security")


# ---------------------------------------------------------------------------
# mTLS Configuration
# ---------------------------------------------------------------------------


@dataclass
class TLSConfig:
    """TLS/mTLS configuration for the worker WebSocket endpoint."""

    enabled: bool = False
    cert_file: str | None = None
    key_file: str | None = None
    ca_file: str | None = None
    require_client_cert: bool = False
    min_tls_version: str = _PROJECT_API_TLS_MIN_VERSION_DEFAULT

    def build_ssl_context(self) -> ssl.SSLContext | None:
        """Build an SSL context for the server side.

        Returns:
            SSLContext configured for TLS/mTLS, or None if TLS is disabled.

        Raises:
            ValueError: If TLS is enabled without both cert_file and key_file.
            FileNotFoundError: If cert/key/CA files don't exist.
            ssl.SSLError: If cert/key are invalid.
        """
        if not self.enabled:
            return None

        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)

        # Minimum TLS version
        if self.min_tls_version == "TLSv1.3":
            ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        else:
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2

        # CA for client cert verification (mTLS) — check before loading server cert
        if self.require_client_cert and self.ca_file:
            ca_path = Path(self.ca_file)
            if not ca_path.exists():
                raise FileNotFoundError(f"CA cert not found: {self.ca_file}")
            ctx.load_verify_locations(cafile=str(ca_path))
            ctx.verify_mode = ssl.CERT_REQUIRED
            logger.info("mTLS enabled: requiring client certificates (CA: %s)", self.ca_file)
        elif self.require_client_cert:
            ctx.verify_mode = ssl.CERT_REQUIRED
            logger.warning("mTLS: require_client_cert=True but no CA file — using system trust store")

        # Server certificate — fail closed on missing or half-configured paths.
        # A TLS-enabled context without a loaded server cert would accept
        # connections under incomplete deployment config (cert XOR key, or
        # neither). Require both paths when TLS is enabled.
        if not self.cert_file or not self.key_file:
            raise ValueError(f"TLS enabled requires both cert_file and key_file (cert_file={self.cert_file!r}, key_file={self.key_file!r})")
        cert_path = Path(self.cert_file)
        key_path = Path(self.key_file)
        if not cert_path.exists():
            raise FileNotFoundError(f"TLS cert not found: {self.cert_file}")
        if not key_path.exists():
            raise FileNotFoundError(f"TLS key not found: {self.key_file}")
        ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
        logger.info("Loaded server TLS certificate: %s", self.cert_file)

        return ctx


# ---------------------------------------------------------------------------
# Connection Rate Limiter
# ---------------------------------------------------------------------------


class ConnectionRateLimiter:
    """Token-bucket rate limiter for WebSocket connection attempts.

    Tracks connection attempts per source identifier (IP address or worker_id).
    Rejects attempts that exceed the configured rate.
    """

    def __init__(
        self,
        max_connections_per_minute: int = 10,
        burst_size: int = 3,
        cleanup_interval: float = _PROJECT_API_RATE_LIMITER_CLEANUP_INTERVAL,
    ) -> None:
        self._max_rate = max_connections_per_minute
        self._burst = burst_size
        self._cleanup_interval = cleanup_interval
        self._buckets: dict[str, _TokenBucket] = {}
        self._lock = Lock()
        self._last_cleanup = time.time()

        logger.info(
            "Rate limiter initialized: %d/min, burst=%d",
            max_connections_per_minute,
            burst_size,
        )

    def allow(self, source_id: str) -> bool:
        """Check if a connection attempt should be allowed.

        Args:
            source_id: Identifier for the connection source (e.g., IP address).

        Returns:
            True if allowed, False if rate-limited.
        """
        now = time.time()
        with self._lock:
            self._maybe_cleanup(now)

            if source_id not in self._buckets:
                # Stamp the bucket with this call's ``now``: the dataclass default reads the clock
                # again, later, and ``consume(now)`` would then see a negative elapsed time and
                # fewer than ``burst`` tokens (at burst 1, a new source's first attempt refused).
                self._buckets[source_id] = _TokenBucket(
                    rate=self._max_rate / 60.0,
                    burst=self._burst,
                    last_refill=now,
                    last_access=now,
                )

            bucket = self._buckets[source_id]
            allowed = bucket.consume(now)

            if not allowed:
                logger.warning("Rate limited connection from %s", source_id)
            return allowed

    def _maybe_cleanup(self, now: float) -> None:
        """Remove stale buckets to prevent memory growth."""
        if now - self._last_cleanup < self._cleanup_interval:
            return
        stale_keys = [k for k, b in self._buckets.items() if now - b.last_access > self._cleanup_interval]
        for k in stale_keys:
            del self._buckets[k]
        if stale_keys:
            logger.debug("Rate limiter cleanup: removed %d stale entries", len(stale_keys))
        self._last_cleanup = now


@dataclass
class _TokenBucket:
    """Simple token bucket for rate limiting."""

    rate: float  # tokens per second
    burst: int
    tokens: float = 0.0
    last_refill: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        self.tokens = float(self.burst)

    def consume(self, now: float) -> bool:
        """Try to consume one token. Returns True if successful."""
        elapsed = now - self.last_refill
        self.tokens = min(float(self.burst), self.tokens + elapsed * self.rate)
        self.last_refill = now
        self.last_access = now

        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False
