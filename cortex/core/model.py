"""Model abstraction layer for Cortex-bren."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import numpy as np

from cortex.core.exceptions import ModelLoadError, InferenceError
from cortex.core.logger import get_logger

logger = get_logger(__name__)


class ModelFormat(Enum):
    """Supported model formats."""
    ONNX = "onnx"
    TORCH = "torch"
    TENSORRT = "tensorrt"
    AUTO = "auto"


@dataclass
class ModelMetadata:
    """Metadata about a loaded model."""
    name: str
    format: ModelFormat
    input_shapes: list[tuple[int, ...]]
    output_shapes: list[tuple[int, ...]]
    precision: str
    device: str
    load_time_ms: float
    parameter_count: int = 0
    version: str = "1.0.0"


@dataclass
class InferenceResult:
    """Result from a model inference."""
    outputs: list[np.ndarray]
    latency_ms: float
    model_name: str
    batch_size: int
    cached: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseModel(ABC):
    """Abstract base class for model implementations."""

    def __init__(self, path: str, device: str = "cpu", precision: str = "fp32"):
        self.path = Path(path)
        self.device = device
        self.precision = precision
        self._loaded = False
        self._metadata: Optional[ModelMetadata] = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def metadata(self) -> Optional[ModelMetadata]:
        return self._metadata

    @abstractmethod
    def load(self) -> None:
        """Load the model into memory."""
        ...

    @abstractmethod
    def predict(self, inputs: list[np.ndarray]) -> list[np.ndarray]:
        """Run inference on inputs."""
        ...

    @abstractmethod
    def unload(self) -> None:
        """Unload the model from memory."""
        ...

    def warmup(self, runs: int = 3) -> float:
        """Warm up the model with dummy inputs.

        Returns:
            Average warmup latency in milliseconds.
        """
        if not self._loaded:
            raise InferenceError("Model not loaded")

        dummy_inputs = [
            np.zeros(shape, dtype=np.float32)
            for shape in self._metadata.input_shapes
        ]

        latencies = []
        for _ in range(runs):
            start = time.perf_counter()
            self.predict(dummy_inputs)
            latencies.append((time.perf_counter() - start) * 1000)

        avg_latency = sum(latencies) / len(latencies)
        logger.info("model_warmup_complete", avg_ms=round(avg_latency, 2), runs=runs)
        return avg_latency


class ONNXModel(BaseModel):
    """ONNX Runtime model implementation."""

    def load(self) -> None:
        try:
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"]
            if "cuda" in self.device:
                providers.insert(0, "CUDAExecutionProvider")

            start = time.perf_counter()
            self._session = ort.InferenceSession(
                str(self.path),
                providers=providers,
            )
            load_time = (time.perf_counter() - start) * 1000

            # Extract metadata
            inputs = self._session.get_inputs()
            outputs = self._session.get_outputs()

            self._metadata = ModelMetadata(
                name=self.path.stem,
                format=ModelFormat.ONNX,
                input_shapes=[tuple(d for d in inp.shape if isinstance(d, int)) for inp in inputs],
                output_shapes=[tuple(d for d in out.shape if isinstance(d, int)) for out in outputs],
                precision=self.precision,
                device=self.device,
                load_time_ms=round(load_time, 2),
            )
            self._loaded = True
            logger.info("model_loaded", model=self.path.name, ms=round(load_time, 2))

        except Exception as e:
            raise ModelLoadError(str(self.path), str(e))

    def predict(self, inputs: list[np.ndarray]) -> list[np.ndarray]:
        if not self._loaded:
            raise InferenceError("Model not loaded")

        try:
            input_names = [inp.name for inp in self._session.get_inputs()]
            feed = {name: arr for name, arr in zip(input_names, inputs)}
            return self._session.run(None, feed)
        except Exception as e:
            raise InferenceError(str(e))

    def unload(self) -> None:
        self._session = None
        self._loaded = False
        self._metadata = None
        logger.info("model_unloaded", model=self.path.name)


class Model:
    """Factory for creating model instances."""

    @staticmethod
    def create(
        path: str,
        format: str = "auto",
        device: str = "cpu",
        precision: str = "fp32",
    ) -> BaseModel:
        """Create a model instance based on format.

        Args:
            path: Path to the model file
            format: Model format (auto, onnx, torch, tensorrt)
            device: Target device (cpu, cuda:0, etc.)
            precision: Model precision (fp32, fp16, int8)

        Returns:
            A BaseModel instance
        """
        model_path = Path(path)

        if format == "auto":
            suffix = model_path.suffix.lower()
            if suffix == ".onnx":
                format = "onnx"
            elif suffix in (".pt", ".pth"):
                format = "torch"
            else:
                format = "onnx"  # Default to ONNX

        if format == "onnx":
            return ONNXModel(path, device, precision)
        else:
            raise ValueError(f"Unsupported model format: {format}")
