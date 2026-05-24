"""Structured pruning for model compression."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from cortex.core.logger import get_logger

logger = get_logger(__name__)


class PruningMethod(Enum):
    """Supported pruning methods."""
    MAGNITUDE = "magnitude"
    STRUCTURED = "structured"
    RANDOM = "random"


@dataclass
class PruningConfig:
    """Configuration for model pruning."""
    method: PruningMethod = PruningMethod.MAGNITUDE
    sparsity: float = 0.5  # Target sparsity (0.0 to 1.0)
    granularity: str = "channel"  # channel, filter, layer
    preserve_bias: bool = True


class Pruner:
    """Model pruning engine.

    Supports magnitude-based, structured, and random pruning
    with configurable sparsity levels.
    """

    def __init__(self, config: Optional[PruningConfig] = None):
        self.config = config or PruningConfig()
        self._masks: dict[str, np.ndarray] = {}

    def compute_magnitude_mask(self, weights: np.ndarray) -> np.ndarray:
        """Compute pruning mask based on weight magnitude.

        Args:
            weights: Weight tensor to prune

        Returns:
            Binary mask (1 = keep, 0 = prune)
        """
        threshold = np.percentile(np.abs(weights), self.config.sparsity * 100)
        mask = (np.abs(weights) > threshold).astype(np.float32)
        return mask

    def compute_structured_mask(self, weights: np.ndarray) -> np.ndarray:
        """Compute structured pruning mask (entire channels/filters)."""
        if weights.ndim < 2:
            return self.compute_magnitude_mask(weights)

        # Compute L2 norm per channel
        norms = np.sqrt(np.sum(weights ** 2, axis=tuple(range(1, weights.ndim))))
        threshold = np.percentile(norms, self.config.sparsity * 100)

        # Create mask: keep entire channel or zero it out
        channel_mask = (norms > threshold).astype(np.float32)
        mask = np.ones_like(weights)
        for i, keep in enumerate(channel_mask):
            if not keep:
                mask[i] = 0.0

        return mask

    def compute_random_mask(self, weights: np.ndarray) -> np.ndarray:
        """Compute random pruning mask."""
        mask = (np.random.random(weights.shape) > self.config.sparsity).astype(np.float32)
        return mask

    def prune(self, weights: np.ndarray, name: str = "") -> tuple[np.ndarray, np.ndarray]:
        """Apply pruning to weights.

        Args:
            weights: Weight tensor to prune
            name: Optional name for tracking

        Returns:
            Tuple of (pruned_weights, mask)
        """
        if self.config.method == PruningMethod.MAGNITUDE:
            mask = self.compute_magnitude_mask(weights)
        elif self.config.method == PruningMethod.STRUCTURED:
            mask = self.compute_structured_mask(weights)
        elif self.config.method == PruningMethod.RANDOM:
            mask = self.compute_random_mask(weights)
        else:
            raise ValueError(f"Unknown pruning method: {self.config.method}")

        pruned = weights * mask

        if name:
            self._masks[name] = mask
            actual_sparsity = 1.0 - np.mean(mask)
            logger.debug(
                "layer_pruned",
                name=name,
                target_sparsity=self.config.sparsity,
                actual_sparsity=round(actual_sparsity, 3),
            )

        return pruned, mask

    def get_sparsity_report(self) -> dict:
        """Get sparsity report for all pruned layers."""
        report = {}
        for name, mask in self._masks.items():
            report[name] = {
                "sparsity": round(1.0 - np.mean(mask), 3),
                "total_params": mask.size,
                "pruned_params": int(np.sum(mask == 0)),
            }
        return report

    def estimate_speedup(self) -> float:
        """Estimate speedup from pruning."""
        if not self._masks:
            return 1.0

        avg_sparsity = np.mean([1.0 - np.mean(m) for m in self._masks.values()])
        # Rough estimate: speedup ≈ 1 / (1 - sparsity)
        return round(1.0 / (1.0 - avg_sparsity), 2)
