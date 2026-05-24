"""Knowledge distillation for model compression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from cortex.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DistillationConfig:
    """Configuration for knowledge distillation."""
    temperature: float = 4.0
    alpha: float = 0.7  # Weight for soft targets
    loss_type: str = "kl_divergence"  # kl_divergence, mse


class Distiller:
    """Knowledge distillation engine.

    Transfers knowledge from a large teacher model to a smaller
    student model using soft targets and temperature scaling.
    """

    def __init__(self, config: Optional[DistillationConfig] = None):
        self.config = config or DistillationConfig()
        self._training_history: list[dict] = []

    def softmax(self, logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Compute softmax with temperature scaling."""
        scaled = logits / temperature
        exp_scaled = np.exp(scaled - np.max(scaled, axis=-1, keepdims=True))
        return exp_scaled / np.sum(exp_scaled, axis=-1, keepdims=True)

    def kl_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """Compute KL divergence between two distributions."""
        # Add small epsilon to avoid log(0)
        eps = 1e-10
        p = np.clip(p, eps, 1.0)
        q = np.clip(q, eps, 1.0)
        return float(np.sum(p * np.log(p / q)))

    def compute_distillation_loss(
        self,
        student_logits: np.ndarray,
        teacher_logits: np.ndarray,
        labels: Optional[np.ndarray] = None,
    ) -> float:
        """Compute distillation loss combining soft and hard targets.

        Args:
            student_logits: Raw outputs from student model
            teacher_logits: Raw outputs from teacher model
            labels: Optional ground truth labels

        Returns:
            Combined distillation loss
        """
        T = self.config.temperature

        # Soft targets from teacher
        teacher_soft = self.softmax(teacher_logits, T)
        student_soft = self.softmax(student_logits, T)

        # Soft loss (KL divergence)
        soft_loss = self.kl_divergence(teacher_soft, student_soft) * (T ** 2)

        if labels is not None:
            # Hard loss (cross-entropy with ground truth)
            student_probs = self.softmax(student_logits, 1.0)
            hard_loss = -np.sum(labels * np.log(student_probs + 1e-10))

            # Combined loss
            total_loss = (
                self.config.alpha * soft_loss +
                (1 - self.config.alpha) * hard_loss
            )
        else:
            total_loss = soft_loss

        return total_loss

    def train_step(
        self,
        student_logits: np.ndarray,
        teacher_logits: np.ndarray,
        labels: Optional[np.ndarray] = None,
    ) -> dict:
        """Perform one distillation training step.

        Returns:
            Dictionary with loss components
        """
        T = self.config.temperature
        teacher_soft = self.softmax(teacher_logits, T)
        student_soft = self.softmax(student_logits, T)

        soft_loss = self.kl_divergence(teacher_soft, student_soft) * (T ** 2)
        hard_loss = 0.0

        if labels is not None:
            student_probs = self.softmax(student_logits, 1.0)
            hard_loss = -np.sum(labels * np.log(student_probs + 1e-10))

        total_loss = self.config.alpha * soft_loss + (1 - self.config.alpha) * hard_loss

        step_info = {
            "total_loss": round(total_loss, 4),
            "soft_loss": round(soft_loss, 4),
            "hard_loss": round(hard_loss, 4),
            "temperature": T,
        }

        self._training_history.append(step_info)
        return step_info

    def get_training_history(self) -> list[dict]:
        """Get training history."""
        return self._training_history

    def estimate_compression_ratio(self, teacher_params: int, student_params: int) -> float:
        """Estimate compression ratio."""
        return round(teacher_params / max(student_params, 1), 2)
