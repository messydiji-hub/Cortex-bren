"""Memory pool management for GPU tensors."""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Optional

from cortex.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class MemoryBlock:
    """A block of allocated memory."""
    size_bytes: int
    device: str
    in_use: bool = False
    data: Any = None


class MemoryPool:
    """Memory pool for efficient GPU memory management.

    Pre-allocates memory blocks to avoid frequent allocation/deallocation
    overhead during inference.
    """

    def __init__(
        self,
        device: str = "cpu",
        initial_pool_mb: float = 256.0,
        max_pool_mb: float = 4096.0,
    ):
        self.device = device
        self._initial_pool_bytes = int(initial_pool_mb * 1024 * 1024)
        self._max_pool_bytes = int(max_pool_mb * 1024 * 1024)
        self._blocks: list[MemoryBlock] = []
        self._allocated_bytes: int = 0
        self._lock = Lock()

        self._initialize_pool()
        logger.info(
            "memory_pool_initialized",
            device=device,
            pool_mb=initial_pool_mb,
            max_mb=max_pool_mb,
        )

    def _initialize_pool(self) -> None:
        """Initialize the memory pool."""
        import numpy as np

        # Pre-allocate blocks
        block_sizes = [
            self._initial_pool_bytes // 4,  # 25% large
            self._initial_pool_bytes // 4,  # 25% medium
            self._initial_pool_bytes // 2,  # 50% small
        ]

        for size in block_sizes:
            try:
                data = np.zeros(size // 4, dtype=np.float32)  # float32 = 4 bytes
                block = MemoryBlock(size_bytes=size, device=self.device, data=data)
                self._blocks.append(block)
                self._allocated_bytes += size
            except MemoryError:
                logger.warning("memory_pool_partial_init", requested_mb=size / 1024 / 1024)
                break

    def allocate(self, size_bytes: int) -> Optional[MemoryBlock]:
        """Allocate a memory block from the pool.

        Args:
            size_bytes: Size of memory block to allocate

        Returns:
            MemoryBlock if available, None if pool is exhausted
        """
        with self._lock:
            # Find best-fit block
            best_block = None
            best_size = float("inf")

            for block in self._blocks:
                if not block.in_use and block.size_bytes >= size_bytes:
                    if block.size_bytes < best_size:
                        best_block = block
                        best_size = block.size_bytes

            if best_block:
                best_block.in_use = True
                return best_block

            # Try to allocate new block if under limit
            if self._allocated_bytes + size_bytes <= self._max_pool_bytes:
                try:
                    import numpy as np
                    data = np.zeros(size_bytes // 4, dtype=np.float32)
                    block = MemoryBlock(
                        size_bytes=size_bytes,
                        device=self.device,
                        in_use=True,
                        data=data,
                    )
                    self._blocks.append(block)
                    self._allocated_bytes += size_bytes
                    return block
                except MemoryError:
                    pass

            return None

    def release(self, block: MemoryBlock) -> None:
        """Release a memory block back to the pool."""
        with self._lock:
            block.in_use = False

    def release_all(self) -> None:
        """Release all memory blocks."""
        with self._lock:
            for block in self._blocks:
                block.in_use = False
            gc.collect()

    def get_stats(self) -> dict:
        """Get memory pool statistics."""
        with self._lock:
            in_use = sum(1 for b in self._blocks if b.in_use)
            used_bytes = sum(b.size_bytes for b in self._blocks if b.in_use)
            return {
                "device": self.device,
                "total_blocks": len(self._blocks),
                "blocks_in_use": in_use,
                "allocated_mb": round(self._allocated_bytes / 1024 / 1024, 1),
                "used_mb": round(used_bytes / 1024 / 1024, 1),
                "utilization": round(in_use / max(len(self._blocks), 1), 2),
            }
