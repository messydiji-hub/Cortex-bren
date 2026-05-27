"""Real-time monitoring dashboard."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

from cortex.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class MetricPoint:
    """A single metric data point."""
    timestamp: float
    value: float
    labels: dict[str, str] = field(default_factory=dict)


class Dashboard:
    """Real-time monitoring dashboard for Cortex-bren.

    Collects and aggregates metrics from all components
    for visualization and alerting.
    """

    def __init__(self, history_size: int = 1000):
        self._metrics: dict[str, deque[MetricPoint]] = {}
        self._history_size = history_size
        self._start_time = time.time()

    def record(self, metric_name: str, value: float, labels: Optional[dict] = None) -> None:
        """Record a metric data point."""
        if metric_name not in self._metrics:
            self._metrics[metric_name] = deque(maxlen=self._history_size)

        self._metrics[metric_name].append(MetricPoint(
            timestamp=time.time(),
            value=value,
            labels=labels or {},
        ))

    def get_metric(self, metric_name: str, last_n: Optional[int] = None) -> list[MetricPoint]:
        """Get metric history."""
        if metric_name not in self._metrics:
            return []

        points = list(self._metrics[metric_name])
        if last_n:
            points = points[-last_n:]

        return points

    def get_latest(self, metric_name: str) -> Optional[float]:
        """Get latest value for a metric."""
        if metric_name in self._metrics and self._metrics[metric_name]:
            return self._metrics[metric_name][-1].value
        return None

    def get_summary(self) -> dict[str, Any]:
        """Get summary of all metrics."""
        summary = {}
        for name, points in self._metrics.items():
            if points:
                values = [p.value for p in points]
                summary[name] = {
                    "latest": values[-1],
                    "min": min(values),
                    "max": max(values),
                    "avg": sum(values) / len(values),
                    "count": len(values),
                }

        return {
            "uptime_seconds": round(time.time() - self._start_time, 1),
            "metrics": summary,
        }

    def clear(self) -> None:
        """Clear all metric history."""
        self._metrics.clear()
