"""GPU device management and monitoring."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Optional

from cortex.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class GPUInfo:
    """Information about a GPU device."""
    id: int
    name: str
    memory_total_mb: float
    memory_used_mb: float
    memory_free_mb: float
    utilization: float
    temperature: float
    power_draw: float


class GPUManager:
    """GPU device manager for multi-GPU inference.

    Handles device discovery, monitoring, and allocation
    for distributed inference workloads.
    """

    def __init__(self):
        self._devices: list[GPUInfo] = []
        self._allocated: dict[int, str] = {}  # device_id -> task_id
        self._discover_devices()

    def _discover_devices(self) -> None:
        """Discover available GPU devices."""
        try:
            # Try nvidia-smi
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )

            if result.returncode == 0:
                for line in result.stdout.strip().split("
"):
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 8:
                        self._devices.append(GPUInfo(
                            id=int(parts[0]),
                            name=parts[1],
                            memory_total_mb=float(parts[2]),
                            memory_used_mb=float(parts[3]),
                            memory_free_mb=float(parts[4]),
                            utilization=float(parts[5]),
                            temperature=float(parts[6]),
                            power_draw=float(parts[7]),
                        ))

                logger.info("gpus_discovered", count=len(self._devices))
            else:
                logger.warning("nvidia_smi_failed", stderr=result.stderr[:200])

        except FileNotFoundError:
            logger.warning("nvidia_smi_not_found")
        except Exception as e:
            logger.warning("gpu_discovery_failed", error=str(e))

    def get_devices(self) -> list[GPUInfo]:
        """Get list of available GPU devices."""
        return self._devices

    def get_device(self, device_id: int) -> Optional[GPUInfo]:
        """Get info for a specific device."""
        for dev in self._devices:
            if dev.id == device_id:
                return dev
        return None

    def allocate_device(self, task_id: str, prefer_free: bool = True) -> Optional[int]:
        """Allocate a GPU device for a task.

        Args:
            task_id: Unique task identifier
            prefer_free: Prefer unallocated devices

        Returns:
            Device ID if allocated, None if no devices available
        """
        # First try to find a free device
        if prefer_free:
            for dev in self._devices:
                if dev.id not in self._allocated and dev.memory_free_mb > 1000:
                    self._allocated[dev.id] = task_id
                    logger.info("device_allocated", device=dev.id, task=task_id)
                    return dev.id

        # Fall back to least utilized
        available = [
            dev for dev in self._devices
            if dev.id not in self._allocated
        ]

        if available:
            best = min(available, key=lambda d: d.utilization)
            self._allocated[best.id] = task_id
            logger.info("device_allocated", device=best.id, task=task_id)
            return best.id

        return None

    def release_device(self, device_id: int) -> None:
        """Release an allocated device."""
        if device_id in self._allocated:
            task_id = self._allocated.pop(device_id)
            logger.info("device_released", device=device_id, task=task_id)

    def get_allocation_map(self) -> dict[int, str]:
        """Get current device allocation map."""
        return dict(self._allocated)

    def refresh(self) -> None:
        """Refresh device information."""
        self._devices.clear()
        self._discover_devices()
