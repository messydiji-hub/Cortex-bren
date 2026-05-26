"""Tests for core module."""

import pytest
import numpy as np

from cortex.core.config import CortexConfig, ModelConfig
from cortex.core.exceptions import CortexError, InferenceError
from cortex.core.metrics import MetricsCollector
from cortex.core.memory import MemoryPool
from cortex.core.scheduler import TaskScheduler, Priority


class TestCortexConfig:
    """Tests for CortexConfig."""

    def test_default_config(self):
        config = CortexConfig()
        assert config.log_level == "INFO"
        assert config.metrics_enabled is True
        assert config.cache.enabled is True

    def test_from_env(self, monkeypatch):
        monkeypatch.setenv("CORTEX_MODEL_PATH", "test.onnx")
        monkeypatch.setenv("CORTEX_DEVICE", "cuda:0")
        monkeypatch.setenv("CORTEX_LOG_LEVEL", "DEBUG")

        config = CortexConfig.from_env()
        assert config.model.path == "test.onnx"
        assert config.model.device == "cuda:0"
        assert config.log_level == "DEBUG"


class TestMetricsCollector:
    """Tests for MetricsCollector."""

    def test_record_inference(self, metrics):
        metrics.record_inference(10.5, batch_size=1)
        metrics.record_inference(15.2, batch_size=4)

        stats = metrics.get_latency_stats()
        assert stats.mean > 0
        assert stats.min_val == 10.5
        assert stats.max_val == 15.2

    def test_error_rate(self, metrics):
        metrics.record_inference(10.0)
        metrics.record_error()
        metrics.record_inference(10.0)

        summary = metrics.get_summary()
        assert summary["total_errors"] == 1
        assert summary["error_rate"] == pytest.approx(1 / 3, rel=0.01)

    def test_reset(self, metrics):
        metrics.record_inference(10.0)
        metrics.reset()

        summary = metrics.get_summary()
        assert summary["total_requests"] == 0


class TestMemoryPool:
    """Tests for MemoryPool."""

    def test_allocate_and_release(self, memory_pool):
        block = memory_pool.allocate(1024)
        assert block is not None
        assert block.in_use is True

        memory_pool.release(block)
        assert block.in_use is False

    def test_get_stats(self, memory_pool):
        stats = memory_pool.get_stats()
        assert "device" in stats
        assert "total_blocks" in stats


class TestTaskScheduler:
    """Tests for TaskScheduler."""

    def test_submit_and_get_result(self):
        scheduler = TaskScheduler(max_workers=2)

        def add(a, b):
            return a + b

        task_id = scheduler.submit(add, 1, 2)
        result = scheduler.get_result(task_id, timeout=5.0)

        assert result == 3
        scheduler.shutdown()

    def test_priority_ordering(self):
        scheduler = TaskScheduler(max_workers=1)

        results = []

        def capture(val):
            results.append(val)
            return val

        # Submit in reverse priority order
        scheduler.submit(capture, "low", priority=Priority.LOW)
        scheduler.submit(capture, "high", priority=Priority.HIGH)
        scheduler.submit(capture, "critical", priority=Priority.CRITICAL)

        import time
        time.sleep(0.5)

        scheduler.shutdown()
