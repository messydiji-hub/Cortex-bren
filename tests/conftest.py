"""Shared test fixtures for Cortex-bren."""

import pytest
import numpy as np

from cortex.core.config import CortexConfig, ModelConfig
from cortex.core.metrics import MetricsCollector
from cortex.core.memory import MemoryPool
from cortex.optim.cache import InferenceCache
from cortex.optim.batcher import DynamicBatcher


@pytest.fixture
def config():
    """Default test configuration."""
    return CortexConfig(
        model=ModelConfig(path="test.onnx", device="cpu"),
    )


@pytest.fixture
def metrics():
    """Fresh metrics collector."""
    return MetricsCollector()


@pytest.fixture
def memory_pool():
    """Test memory pool."""
    return MemoryPool(device="cpu", initial_pool_mb=16.0, max_pool_mb=64.0)


@pytest.fixture
def cache():
    """Test inference cache."""
    return InferenceCache(max_size=100, ttl_seconds=60.0)


@pytest.fixture
def batcher():
    """Test dynamic batcher."""
    return DynamicBatcher(max_batch_size=8, max_latency_ms=100.0)


@pytest.fixture
def sample_inputs():
    """Sample input tensors."""
    return [np.random.randn(1, 3, 224, 224).astype(np.float32)]


@pytest.fixture
def sample_batch():
    """Sample batch of inputs."""
    return [np.random.randn(1, 3, 224, 224).astype(np.float32) for _ in range(4)]
