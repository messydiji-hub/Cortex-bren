"""Performance profiler for bottleneck identification."""

from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional

from cortex.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ProfileEntry:
    """A profiling measurement."""
    name: str
    duration_ms: float
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)


class Profiler:
    """Performance profiler for identifying bottlenecks.

    Provides context manager for timing code sections
    and aggregating statistics.
    """

    def __init__(self):
        self._entries: list[ProfileEntry] = []
        self._stats: dict[str, list[float]] = defaultdict(list)
        self._active_sections: dict[str, float] = {}

    @contextmanager
    def profile(self, name: str, **metadata):
        """Context manager for profiling a code section.

        Usage:
            with profiler.profile("inference", model="resnet50"):
                result = model.predict(input)
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            duration_ms = (time.perf_counter() - start) * 1000

            entry = ProfileEntry(
                name=name,
                duration_ms=round(duration_ms, 3),
                metadata=metadata,
            )

            self._entries.append(entry)
            self._stats[name].append(duration_ms)

    def start_section(self, name: str) -> None:
        """Start timing a named section."""
        self._active_sections[name] = time.perf_counter()

    def end_section(self, name: str) -> Optional[float]:
        """End timing a named section.

        Returns:
            Duration in milliseconds
        """
        if name not in self._active_sections:
            return None

        duration_ms = (time.perf_counter() - self._active_sections.pop(name)) * 1000
        self._stats[name].append(duration_ms)

        return round(duration_ms, 3)

    def get_stats(self, name: Optional[str] = None) -> dict:
        """Get profiling statistics.

        Args:
            name: Optional section name to filter by

        Returns:
            Statistics dictionary
        """
        if name:
            if name not in self._stats:
                return {}

            values = self._stats[name]
            return {
                "name": name,
                "count": len(values),
                "total_ms": round(sum(values), 2),
                "mean_ms": round(sum(values) / len(values), 2),
                "min_ms": round(min(values), 2),
                "max_ms": round(max(values), 2),
            }

        # Return stats for all sections
        result = {}
        for section_name, values in self._stats.items():
            result[section_name] = {
                "count": len(values),
                "total_ms": round(sum(values), 2),
                "mean_ms": round(sum(values) / len(values), 2),
                "min_ms": round(min(values), 2),
                "max_ms": round(max(values), 2),
            }

        return result

    def get_bottlenecks(self, top_n: int = 5) -> list[dict]:
        """Identify top bottlenecks by total time."""
        bottlenecks = []
        for name, values in self._stats.items():
            bottlenecks.append({
                "name": name,
                "total_ms": round(sum(values), 2),
                "count": len(values),
                "mean_ms": round(sum(values) / len(values), 2),
            })

        bottlenecks.sort(key=lambda x: x["total_ms"], reverse=True)
        return bottlenecks[:top_n]

    def reset(self) -> None:
        """Reset all profiling data."""
        self._entries.clear()
        self._stats.clear()
        self._active_sections.clear()

    def report(self) -> str:
        """Generate a human-readable profiling report."""
        lines = ["=" * 60, "PROFILING REPORT", "=" * 60]

        stats = self.get_stats()
        for name, data in sorted(stats.items(), key=lambda x: x[1]["total_ms"], reverse=True):
            lines.append(f"
{name}:")
            lines.append(f"  Calls: {data['count']}")
            lines.append(f"  Total: {data['total_ms']:.2f}ms")
            lines.append(f"  Mean:  {data['mean_ms']:.2f}ms")
            lines.append(f"  Min:   {data['min_ms']:.2f}ms")
            lines.append(f"  Max:   {data['max_ms']:.2f}ms")

        lines.append("
" + "=" * 60)
        return "
".join(lines)
