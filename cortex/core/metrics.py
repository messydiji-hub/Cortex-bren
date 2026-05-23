"""Metrics collection and aggregation for Cortex-bren."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from threading import Lock
from typing import Optional


@dataclass
class LatencyStats:
    """Latency statistics."""
    p50: float = 0.0
    p90: float = 0.0
    p95: float = 0.0
    p99: float = 0.0
    mean: float = 0.0
    min_val: float = float("inf")
    max_val: float = 0.0


class MetricsCollector:
    """Thread-safe metrics collector for inference operations."""

    def __init__(self, window_size: int = 10000):
        self._window_size = window_size
        self._latencies: deque[float] = deque(maxlen=window_size)
        self._batch_sizes: deque[int] = deque(maxlen=window_size)
        self._errors: int = 0
        self._total_requests: int = 0
        self._start_time: float = time.time()
        self._lock = Lock()

    def record_inference(self, latency_ms: float, batch_size: int = 1) -> None:
        """Record an inference operation."""
        with self._lock:
            self._latencies.append(latency_ms)
            self._batch_sizes.append(batch_size)
            self._total_requests += 1

    def record_error(self) -> None:
        """Record an error."""
        with self._lock:
            self._errors += 1

    def _percentile(self, data: list[float], p: float) -> float:
        """Calculate percentile from sorted data."""
        if not data:
            return 0.0
        sorted_data = sorted(data)
        idx = int(len(sorted_data) * p / 100)
        return sorted_data[min(idx, len(sorted_data) - 1)]

    def get_latency_stats(self) -> LatencyStats:
        """Get latency statistics."""
        with self._lock:
            if not self._latencies:
                return LatencyStats()

            latencies = list(self._latencies)
            return LatencyStats(
                p50=self._percentile(latencies, 50),
                p90=self._percentile(latencies, 90),
                p95=self._percentile(latencies, 95),
                p99=self._percentile(latencies, 99),
                mean=sum(latencies) / len(latencies),
                min_val=min(latencies),
                max_val=max(latencies),
            )

    def get_summary(self) -> dict:
        """Get metrics summary."""
        latency = self.get_latency_stats()
        uptime = time.time() - self._start_time

        return {
            "total_requests": self._total_requests,
            "total_errors": self._errors,
            "error_rate": self._errors / max(self._total_requests, 1),
            "requests_per_second": self._total_requests / max(uptime, 1),
            "latency": {
                "p50_ms": round(latency.p50, 2),
                "p90_ms": round(latency.p90, 2),
                "p95_ms": round(latency.p95, 2),
                "p99_ms": round(latency.p99, 2),
                "mean_ms": round(latency.mean, 2),
            },
            "uptime_seconds": round(uptime, 1),
        }

    def reset(self) -> None:
        """Reset all metrics."""
        with self._lock:
            self._latencies.clear()
            self._batch_sizes.clear()
            self._errors = 0
            self._total_requests = 0
            self._start_time = time.time()
