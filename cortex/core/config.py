"""Configuration management for Cortex-bren."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ModelConfig:
    """Configuration for model loading and inference."""

    path: str
    format: str = "auto"  # auto, onnx, torch, tensorrt
    device: str = "cuda:0"
    precision: str = "fp32"  # fp32, fp16, int8
    max_batch_size: int = 32
    timeout: float = 30.0
    warmup_runs: int = 3


@dataclass
class CacheConfig:
    """Configuration for inference result caching."""

    enabled: bool = True
    max_size: int = 10000
    ttl_seconds: float = 300.0
    eviction_policy: str = "lru"  # lru, lfu, fifo


@dataclass
class BatchingConfig:
    """Configuration for dynamic batching."""

    enabled: bool = True
    max_batch_size: int = 32
    max_latency_ms: float = 50.0
    queue_size: int = 1000


@dataclass
class ServerConfig:
    """Configuration for the API server."""

    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    auth_enabled: bool = True
    rate_limit_rpm: int = 1000


@dataclass
class CortexConfig:
    """Main configuration for Cortex-bren platform."""

    model: ModelConfig = field(default_factory=lambda: ModelConfig(path=""))
    cache: CacheConfig = field(default_factory=CacheConfig)
    batching: BatchingConfig = field(default_factory=BatchingConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    log_level: str = "INFO"
    metrics_enabled: bool = True
    profiling_enabled: bool = False

    @classmethod
    def from_env(cls) -> CortexConfig:
        """Load configuration from environment variables."""
        return cls(
            model=ModelConfig(
                path=os.getenv("CORTEX_MODEL_PATH", ""),
                device=os.getenv("CORTEX_DEVICE", "cuda:0"),
                precision=os.getenv("CORTEX_PRECISION", "fp32"),
            ),
            log_level=os.getenv("CORTEX_LOG_LEVEL", "INFO"),
            metrics_enabled=os.getenv("CORTEX_METRICS", "1") == "1",
        )

    @classmethod
    def from_file(cls, path: str | Path) -> CortexConfig:
        """Load configuration from a TOML/JSON file."""
        import json

        path = Path(path)
        if path.suffix == ".json":
            with open(path) as f:
                data = json.load(f)
            return cls(**data)
        raise ValueError(f"Unsupported config format: {path.suffix}")
