"""Task orchestrator for distributed inference."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from cortex.distributed.gpu_manager import GPUManager
from cortex.distributed.load_balancer import LoadBalancer, WorkerNode
from cortex.core.logger import get_logger

logger = get_logger(__name__)


class TaskStatus(Enum):
    """Task execution status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class InferenceTask:
    """A distributed inference task."""
    id: str
    model: str
    inputs: Any
    status: TaskStatus = TaskStatus.PENDING
    worker_id: Optional[str] = None
    device_id: Optional[int] = None
    result: Any = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None

    @property
    def latency_ms(self) -> Optional[float]:
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at) * 1000
        return None


class Orchestrator:
    """Orchestrator for managing distributed inference tasks.

    Coordinates task submission, worker assignment, and result
    collection across a cluster of inference workers.
    """

    def __init__(
        self,
        load_balancer: Optional[LoadBalancer] = None,
        gpu_manager: Optional[GPUManager] = None,
    ):
        self._load_balancer = load_balancer or LoadBalancer()
        self._gpu_manager = gpu_manager or GPUManager()
        self._tasks: dict[str, InferenceTask] = {}
        self._completed_tasks: list[InferenceTask] = []

    def submit_task(
        self,
        model: str,
        inputs: Any,
        require_gpu: bool = True,
    ) -> str:
        """Submit an inference task.

        Returns:
            Task ID for tracking
        """
        task_id = str(uuid.uuid4())[:8]

        task = InferenceTask(
            id=task_id,
            model=model,
            inputs=inputs,
        )

        self._tasks[task_id] = task

        # Try to assign to a worker
        if require_gpu:
            device_id = self._gpu_manager.allocate_device(task_id)
            if device_id is not None:
                task.device_id = device_id

        worker = self._load_balancer.select_worker()
        if worker:
            task.worker_id = worker.id
            task.status = TaskStatus.RUNNING
            task.started_at = time.time()
            worker.current_load += 1

            logger.info(
                "task_assigned",
                task_id=task_id,
                worker=worker.id,
                device=task.device_id,
            )
        else:
            logger.warning("no_workers_available", task_id=task_id)

        return task_id

    def complete_task(self, task_id: str, result: Any) -> None:
        """Mark a task as completed with results."""
        if task_id in self._tasks:
            task = self._tasks[task_id]
            task.status = TaskStatus.COMPLETED
            task.result = result
            task.completed_at = time.time()

            # Release GPU
            if task.device_id is not None:
                self._gpu_manager.release_device(task.device_id)

            # Update worker load
            if task.worker_id:
                for worker in self._load_balancer.get_workers():
                    if worker.id == task.worker_id:
                        worker.current_load = max(0, worker.current_load - 1)
                        break

            self._completed_tasks.append(task)
            logger.info("task_completed", task_id=task_id, latency_ms=task.latency_ms)

    def fail_task(self, task_id: str, error: str) -> None:
        """Mark a task as failed."""
        if task_id in self._tasks:
            task = self._tasks[task_id]
            task.status = TaskStatus.FAILED
            task.error = error
            task.completed_at = time.time()

            if task.device_id is not None:
                self._gpu_manager.release_device(task.device_id)

            logger.error("task_failed", task_id=task_id, error=error)

    def get_task(self, task_id: str) -> Optional[InferenceTask]:
        """Get task by ID."""
        return self._tasks.get(task_id)

    def get_stats(self) -> dict:
        """Get orchestrator statistics."""
        statuses = {}
        for task in self._tasks.values():
            status = task.status.value
            statuses[status] = statuses.get(status, 0) + 1

        return {
            "total_tasks": len(self._tasks),
            "task_statuses": statuses,
            "workers": len(self._load_balancer.get_workers()),
            "healthy_workers": len(self._load_balancer.get_healthy_workers()),
            "gpu_devices": len(self._gpu_manager.get_devices()),
        }
