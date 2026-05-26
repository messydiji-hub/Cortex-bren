"""Load balancing strategies for distributed inference."""

from __future__ import annotations

import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from cortex.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class WorkerNode:
    """A worker node in the inference cluster."""
    id: str
    host: str
    port: int
    device: str = "cpu"
    current_load: int = 0
    max_load: int = 100
    healthy: bool = True
    last_heartbeat: float = field(default_factory=time.time)

    @property
    def load_ratio(self) -> float:
        return self.current_load / max(self.max_load, 1)

    @property
    def is_available(self) -> bool:
        return self.healthy and self.current_load < self.max_load


class LoadBalancingStrategy(ABC):
    """Abstract base class for load balancing strategies."""

    @abstractmethod
    def select_worker(self, workers: list[WorkerNode]) -> Optional[WorkerNode]:
        """Select a worker for the next request."""
        ...


class RoundRobinStrategy(LoadBalancingStrategy):
    """Round-robin load balancing."""

    def __init__(self):
        self._index = 0

    def select_worker(self, workers: list[WorkerNode]) -> Optional[WorkerNode]:
        available = [w for w in workers if w.is_available]
        if not available:
            return None

        worker = available[self._index % len(available)]
        self._index += 1
        return worker


class LeastLoadedStrategy(LoadBalancingStrategy):
    """Select worker with lowest current load."""

    def select_worker(self, workers: list[WorkerNode]) -> Optional[WorkerNode]:
        available = [w for w in workers if w.is_available]
        if not available:
            return None

        return min(available, key=lambda w: w.load_ratio)


class WeightedRandomStrategy(LoadBalancingStrategy):
    """Weighted random selection based on available capacity."""

    def select_worker(self, workers: list[WorkerNode]) -> Optional[WorkerNode]:
        available = [w for w in workers if w.is_available]
        if not available:
            return None

        weights = [w.max_load - w.current_load for w in available]
        total = sum(weights)

        if total <= 0:
            return random.choice(available)

        r = random.uniform(0, total)
        cumulative = 0
        for worker, weight in zip(available, weights):
            cumulative += weight
            if r <= cumulative:
                return worker

        return available[-1]


class LoadBalancer:
    """Load balancer for distributing inference requests."""

    def __init__(self, strategy: str = "least_loaded"):
        self._workers: list[WorkerNode] = []
        self._strategy = self._create_strategy(strategy)

    def _create_strategy(self, name: str) -> LoadBalancingStrategy:
        strategies = {
            "round_robin": RoundRobinStrategy,
            "least_loaded": LeastLoadedStrategy,
            "weighted_random": WeightedRandomStrategy,
        }

        if name not in strategies:
            raise ValueError(f"Unknown strategy: {name}")

        return strategies[name]()

    def add_worker(self, worker: WorkerNode) -> None:
        """Add a worker node to the pool."""
        self._workers.append(worker)
        logger.info("worker_added", worker_id=worker.id, host=worker.host)

    def remove_worker(self, worker_id: str) -> None:
        """Remove a worker node from the pool."""
        self._workers = [w for w in self._workers if w.id != worker_id]
        logger.info("worker_removed", worker_id=worker_id)

    def select_worker(self) -> Optional[WorkerNode]:
        """Select the next worker for a request."""
        return self._strategy.select_worker(self._workers)

    def get_workers(self) -> list[WorkerNode]:
        """Get all registered workers."""
        return self._workers

    def get_healthy_workers(self) -> list[WorkerNode]:
        """Get only healthy workers."""
        return [w for w in self._workers if w.healthy]

    def mark_unhealthy(self, worker_id: str) -> None:
        """Mark a worker as unhealthy."""
        for worker in self._workers:
            if worker.id == worker_id:
                worker.healthy = False
                logger.warning("worker_marked_unhealthy", worker_id=worker_id)
                break
