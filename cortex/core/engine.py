"""Core inference engine for Cortex-bren."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from cortex.core.config import CortexConfig, ModelConfig
from cortex.core.exceptions import CortexError, InferenceError
from cortex.core.logger import get_logger
from cortex.core.model import InferenceResult, Model, BaseModel
from cortex.core.metrics import MetricsCollector
from cortex.core.memory import MemoryPool
from cortex.core.scheduler import TaskScheduler

logger = get_logger(__name__)


class CortexEngine:
    """High-performance inference engine with optimization capabilities.

    This is the main entry point for running inference with Cortex-bren.
    It handles model loading, optimization, batching, and caching.

    Example:
        >>> engine = CortexEngine(
        ...     model_path="models/resnet50.onnx",
        ...     device="cuda:0",
        ...     optimization_level=2
        ... )
        >>> result = engine.predict(image_tensor)
        >>> print(result.latency_ms)
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        precision: str = "fp32",
        optimization_level: int = 1,
        config: Optional[CortexConfig] = None,
    ):
        """Initialize the Cortex engine.

        Args:
            model_path: Path to the model file
            device: Target device (cpu, cuda:0, etc.)
            precision: Model precision (fp32, fp16, int8)
            optimization_level: 0=none, 1=basic, 2=aggressive
            config: Optional full configuration
        """
        self.config = config or CortexConfig()
        self.device = device
        self.optimization_level = optimization_level

        # Initialize components
        self._model: Optional[BaseModel] = None
        self._model_path = model_path
        self._precision = precision
        self._metrics = MetricsCollector()
        self._memory = MemoryPool(device=device)
        self._scheduler = TaskScheduler()
        self._request_count = 0

        # Auto-load model
        self._load_model()

        logger.info(
            "engine_initialized",
            model=model_path,
            device=device,
            precision=precision,
            opt_level=optimization_level,
        )

    def _load_model(self) -> None:
        """Load and prepare the model."""
        self._model = Model.create(
            path=self._model_path,
            device=self.device,
            precision=self._precision,
        )
        self._model.load()

        # Warmup
        if self._model.metadata:
            self._model.warmup(runs=3)

    @property
    def model_metadata(self):
        """Get metadata about the loaded model."""
        return self._model.metadata if self._model else None

    def predict(self, inputs: np.ndarray | list[np.ndarray]) -> InferenceResult:
        """Run inference on a single input or batch.

        Args:
            inputs: Input tensor(s) as numpy array(s)

        Returns:
            InferenceResult with outputs and metadata
        """
        if isinstance(inputs, np.ndarray):
            inputs = [inputs]

        start = time.perf_counter()

        try:
            outputs = self._model.predict(inputs)
            latency_ms = (time.perf_counter() - start) * 1000

            self._request_count += 1
            self._metrics.record_inference(latency_ms, len(inputs[0]))

            return InferenceResult(
                outputs=outputs,
                latency_ms=round(latency_ms, 3),
                model_name=self._model.metadata.name if self._model.metadata else "unknown",
                batch_size=len(inputs[0]) if inputs else 0,
            )

        except Exception as e:
            self._metrics.record_error()
            raise InferenceError(str(e))

    def predict_batch(self, batch: list[np.ndarray]) -> list[InferenceResult]:
        """Run inference on multiple inputs with automatic batching.

        Args:
            batch: List of input tensors

        Returns:
            List of InferenceResults
        """
        results = []
        batch_size = self.config.batching.max_batch_size

        for i in range(0, len(batch), batch_size):
            chunk = batch[i:i + batch_size]
            result = self.predict(chunk)
            results.append(result)

        return results

    def get_stats(self) -> dict:
        """Get engine statistics."""
        return {
            "model": self._model.metadata.name if self._model and self._model.metadata else None,
            "device": self.device,
            "precision": self._precision,
            "optimization_level": self.optimization_level,
            "total_requests": self._request_count,
            "metrics": self._metrics.get_summary(),
            "memory": self._memory.get_stats(),
        }

    def shutdown(self) -> None:
        """Gracefully shutdown the engine."""
        logger.info("engine_shutting_down", total_requests=self._request_count)
        if self._model:
            self._model.unload()
        self._memory.release_all()
        self._scheduler.shutdown()
