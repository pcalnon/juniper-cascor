"""Worker infrastructure for WebSocket-based distributed candidate training.

``/ws/v1/workers`` is served by juniper-service-core's worker pool through cascor's adapter
(:mod:`api.workers.shared_pool`); this package keeps the cascade-bound parts: the wire protocol, the adapter,
security, audit and metrics.
"""

from api.workers.protocol import BinaryFrame, MessageType, WorkerProtocol

__all__ = [
    "BinaryFrame",
    "MessageType",
    "WorkerProtocol",
]
