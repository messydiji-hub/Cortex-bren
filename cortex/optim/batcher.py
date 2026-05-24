"""Dynamic batching for optimal GPU utilization."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from cortex.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class BatchRequest:
    """A pending batch request."""
    id: str
    inputs: list[np.ndarray]
    created_at: float = field(default_factory=time.time)
    event: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: Optional[Exception] = None


class DynamicBatcher:
    """Dynamic batching engine for inference requests.

    Collects individual requests and batches them together
    for optimal GPU utilization. Respects both batch size
    limits and latency deadlines.
    """

    def __init__(
        self,
        max_batch_size: int = 32,
        max_latency_ms: float = 50.0,
        queue_size: int = 1000,
    ):
        self._max_batch_size = max_batch_size
        self._max_latency_ms = max_latency_ms
        self._queue: deque[BatchRequest] = deque(maxlen=queue_size)
        self._lock = threading.Lock()
        self._counter = 0
        self._total_batches: int = 0
        self._total_requests: int = 0

        logger.info(
            "batcher_initialized",
            max_batch=max_batch_size,
            max_latency_ms=max_latency_ms,
        )

    def submit(self, inputs: list[np.ndarray]) -> BatchRequest:
        """Submit inputs for batched processing.

        Returns:
            BatchRequest that can be waited on for results
        """
        with self._lock:
            self._counter += 1
            request = BatchRequest(
                id=f"req_{self._counter}",
                inputs=inputs,
            )
            self._queue.append(request)
            self._total_requests += 1

        return request

    def collect_batch(self) -> list[BatchRequest]:
        """Collect a batch of pending requests.

        Respects both max_batch_size and max_latency_ms.
        """
        batch: list[BatchRequest] = []
        deadline = time.time() + (self._max_latency_ms / 1000.0)

        while len(batch) < self._max_batch_size:
            # Check deadline
            remaining = deadline - time.time()
            if remaining <= 0:
                break

            with self._lock:
                if self._queue:
                    # Get oldest request
                    request = self._queue[0]

                    # Check if request has waited too long
                    age_ms = (time.time() - request.created_at) * 1000
                    if age_ms >= self._max_latency_ms:
                        self._queue.popleft()
                        batch.append(request)
                        continue

                    # If we have requests and room, take it
                    if len(batch) < self._max_batch_size:
                        self._queue.popleft()
                        batch.append(request)
                    else:
                        break
                else:
                    # No requests, wait a bit
                    time.sleep(min(remaining, 0.001))

        if batch:
            self._total_batches += 1
            logger.debug(
                "batch_collected",
                size=len(batch),
                queue_remaining=len(self._queue),
            )

        return batch

    def get_stats(self) -> dict:
        """Get batcher statistics."""
        with self._lock:
            return {
                "queue_size": len(self._queue),
                "max_batch_size": self._max_batch_size,
                "max_latency_ms": self._max_latency_ms,
                "total_batches": self._total_batches,
                "total_requests": self._total_requests,
                "avg_batch_size": round(
                    self._total_requests / max(self._total_batches, 1), 1
                ),
            }
