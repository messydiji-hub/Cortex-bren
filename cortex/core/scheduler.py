"""Task scheduler with priority queues for Cortex-bren."""

from __future__ import annotations

import heapq
import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable, Optional

from cortex.core.logger import get_logger

logger = get_logger(__name__)


class Priority(IntEnum):
    """Task priority levels."""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


@dataclass
class Task:
    """A scheduled task."""
    id: str
    func: Callable
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)
    priority: Priority = Priority.NORMAL
    created_at: float = field(default_factory=time.time)
    timeout: float = 30.0

    def __lt__(self, other: Task) -> bool:
        return self.priority > other.priority  # Higher priority = lower value


class TaskScheduler:
    """Priority-based task scheduler for inference operations."""

    def __init__(self, max_workers: int = 4):
        self._max_workers = max_workers
        self._queue: list[Task] = []
        self._results: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._shutdown_flag = False
        self._task_counter = 0

        # Start worker threads
        self._workers: list[threading.Thread] = []
        for i in range(max_workers):
            worker = threading.Thread(target=self._worker_loop, daemon=True)
            worker.start()
            self._workers.append(worker)

        logger.info("scheduler_initialized", workers=max_workers)

    def submit(
        self,
        func: Callable,
        *args: Any,
        priority: Priority = Priority.NORMAL,
        timeout: float = 30.0,
        **kwargs: Any,
    ) -> str:
        """Submit a task for execution.

        Returns:
            Task ID for retrieving results
        """
        with self._lock:
            self._task_counter += 1
            task_id = f"task_{self._task_counter}"

            task = Task(
                id=task_id,
                func=func,
                args=args,
                kwargs=kwargs,
                priority=priority,
                timeout=timeout,
            )

            heapq.heappush(self._queue, task)
            return task_id

    def get_result(self, task_id: str, timeout: float = 30.0) -> Any:
        """Get the result of a submitted task."""
        start = time.time()
        while time.time() - start < timeout:
            with self._lock:
                if task_id in self._results:
                    return self._results.pop(task_id)
            time.sleep(0.01)

        raise TimeoutError(f"Task {task_id} timed out after {timeout}s")

    def _worker_loop(self) -> None:
        """Worker thread loop."""
        while not self._shutdown_flag:
            task = None
            with self._lock:
                if self._queue:
                    task = heapq.heappop(self._queue)

            if task:
                try:
                    result = task.func(*task.args, **task.kwargs)
                    with self._lock:
                        self._results[task.id] = result
                except Exception as e:
                    with self._lock:
                        self._results[task.id] = e
            else:
                time.sleep(0.01)

    def shutdown(self) -> None:
        """Shutdown the scheduler."""
        self._shutdown_flag = True
        for worker in self._workers:
            worker.join(timeout=5.0)
        logger.info("scheduler_shutdown")

    @property
    def queue_size(self) -> int:
        """Get current queue size."""
        with self._lock:
            return len(self._queue)
