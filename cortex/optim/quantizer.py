"""Model quantization for INT8/FP16 inference."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from cortex.core.logger import get_logger

logger = get_logger(__name__)


class QuantizationType(Enum):
    """Supported quantization types."""
    FP16 = "fp16"
    INT8 = "int8"
    DYNAMIC_INT8 = "dynamic_int8"


@dataclass
class QuantizationConfig:
    """Configuration for model quantization."""
    quant_type: QuantizationType = QuantizationType.FP16
    calibration_samples: int = 100
    per_channel: bool = True
    symmetric: bool = True
    accuracy_threshold: float = 0.99  # Minimum accuracy retention


class Quantizer:
    """Model quantization engine.

    Supports FP16 and INT8 quantization with calibration
    for minimal accuracy loss.
    """

    def __init__(self, config: Optional[QuantizationConfig] = None):
        self.config = config or QuantizationConfig()
        self._calibration_data: list[np.ndarray] = []
        self._scale: Optional[np.ndarray] = None
        self._zero_point: Optional[np.ndarray] = None

    def add_calibration_data(self, data: np.ndarray) -> None:
        """Add calibration data for INT8 quantization."""
        self._calibration_data.append(data)
        logger.debug("calibration_data_added", samples=len(self._calibration_data))

    def compute_quantization_params(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute scale and zero point for INT8 quantization.

        Args:
            data: Calibration data tensor

        Returns:
            Tuple of (scale, zero_point) arrays
        """
        if self.config.symmetric:
            # Symmetric quantization: range [-max_abs, max_abs] -> [-127, 127]
            max_abs = np.max(np.abs(data))
            scale = max_abs / 127.0
            zero_point = np.zeros_like(scale)
        else:
            # Asymmetric quantization: range [min, max] -> [0, 255]
            min_val = np.min(data)
            max_val = np.max(data)
            scale = (max_val - min_val) / 255.0
            zero_point = np.round(-min_val / scale)

        self._scale = scale
        self._zero_point = zero_point

        return scale, zero_point

    def quantize_fp16(self, data: np.ndarray) -> np.ndarray:
        """Quantize data to FP16."""
        return data.astype(np.float16)

    def quantize_int8(self, data: np.ndarray) -> np.ndarray:
        """Quantize data to INT8."""
        if self._scale is None:
            self.compute_quantization_params(data)

        # Quantize: q = round(data / scale + zero_point)
        quantized = np.round(data / self._scale + self._zero_point)
        quantized = np.clip(quantized, -128, 127).astype(np.int8)

        return quantized

    def dequantize_int8(self, quantized: np.ndarray) -> np.ndarray:
        """Dequantize INT8 data back to float32."""
        if self._scale is None:
            raise ValueError("Quantization parameters not computed")

        # Dequantize: data = (q - zero_point) * scale
        return (quantized.astype(np.float32) - self._zero_point) * self._scale

    def quantize(self, data: np.ndarray) -> np.ndarray:
        """Quantize data based on configured type."""
        if self.config.quant_type == QuantizationType.FP16:
            return self.quantize_fp16(data)
        elif self.config.quant_type in (QuantizationType.INT8, QuantizationType.DYNAMIC_INT8):
            return self.quantize_int8(data)
        else:
            raise ValueError(f"Unsupported quantization type: {self.config.quant_type}")

    def estimate_speedup(self) -> float:
        """Estimate speedup from quantization."""
        speedups = {
            QuantizationType.FP16: 1.8,
            QuantizationType.INT8: 3.0,
            QuantizationType.DYNAMIC_INT8: 2.5,
        }
        return speedups.get(self.config.quant_type, 1.0)

    def estimate_memory_reduction(self) -> float:
        """Estimate memory reduction ratio."""
        reductions = {
            QuantizationType.FP16: 0.5,  # 2x smaller
            QuantizationType.INT8: 0.25,  # 4x smaller
            QuantizationType.DYNAMIC_INT8: 0.25,
        }
        return reductions.get(self.config.quant_type, 1.0)
