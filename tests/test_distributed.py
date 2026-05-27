"""Tests for distributed module."""

import pytest

from cortex.distributed.gpu_manager import GPUManager
from cortex.distributed.load_balancer import (
    LoadBalancer,
    WorkerNode,
    RoundRobinStrategy,
    LeastLoadedStrategy,
)
from cortex.distributed.orchestrator import Orchestrator, TaskStatus


class TestGPUManager:
    """Tests for GPUManager."""

    def test_get_devices(self):
        manager = GPUManager()
        devices = manager.get_devices()
        # May be empty on CI without GPU
        assert isinstance(devices, list)

    def test_allocate_release(self):
        manager = GPUManager()
        if manager.get_devices():
            device_id = manager.allocate_device("test-task")
            assert device_id is not None
            assert device_id in manager.get_allocation_map()

            manager.release_device(device_id)
            assert device_id not in manager.get_allocation_map()


class TestLoadBalancer:
    """Tests for LoadBalancer."""

    def test_round_robin(self):
        strategy = RoundRobinStrategy()
        workers = [
            WorkerNode(id="w1", host="h1", port=8001),
            WorkerNode(id="w2", host="h2", port=8002),
        ]

        selections = [strategy.select_worker(workers).id for _ in range(4)]
        assert selections == ["w1", "w2", "w1", "w2"]

    def test_least_loaded(self):
        strategy = LeastLoadedStrategy()
        workers = [
            WorkerNode(id="w1", host="h1", port=8001, current_load=50, max_load=100),
            WorkerNode(id="w2", host="h2", port=8002, current_load=20, max_load=100),
        ]

        selected = strategy.select_worker(workers)
        assert selected.id == "w2"

    def test_unhealthy_worker_skipped(self):
        strategy = RoundRobinStrategy()
        workers = [
            WorkerNode(id="w1", host="h1", port=8001, healthy=False),
            WorkerNode(id="w2", host="h2", port=8002),
        ]

        selected = strategy.select_worker(workers)
        assert selected.id == "w2"


class TestOrchestrator:
    """Tests for Orchestrator."""

    def test_submit_task(self):
        orchestrator = Orchestrator()

        # Add a worker
        worker = WorkerNode(id="w1", host="localhost", port=8001)
        orchestrator._load_balancer.add_worker(worker)

        task_id = orchestrator.submit_task(
            model="test-model",
            inputs={"data": [1, 2, 3]},
            require_gpu=False,
        )

        task = orchestrator.get_task(task_id)
        assert task is not None
        assert task.status == TaskStatus.RUNNING

    def test_complete_task(self):
        orchestrator = Orchestrator()

        worker = WorkerNode(id="w1", host="localhost", port=8001)
        orchestrator._load_balancer.add_worker(worker)

        task_id = orchestrator.submit_task(
            model="test-model",
            inputs={"data": [1, 2, 3]},
            require_gpu=False,
        )

        orchestrator.complete_task(task_id, result={"output": [4, 5, 6]})

        task = orchestrator.get_task(task_id)
        assert task.status == TaskStatus.COMPLETED
        assert task.result == {"output": [4, 5, 6]}
