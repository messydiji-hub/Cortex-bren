"""LRU result caching with TTL for inference results."""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Any, Optional

import numpy as np

from cortex.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class CacheEntry:
    """A cached inference result."""
    key: str
    value: Any
    created_at: float
    ttl: float
    access_count: int = 0
    last_accessed: float = 0.0

    @property
    def is_expired(self) -> bool:
        return time.time() - self.created_at > self.ttl

    @property
    def age_seconds(self) -> float:
        return time.time() - self.created_at


class InferenceCache:
    """LRU cache with TTL for inference results.

    Caches model outputs to avoid redundant computation
    for identical or similar inputs.
    """

    def __init__(
        self,
        max_size: int = 10000,
        ttl_seconds: float = 300.0,
        hash_precision: int = 6,
    ):
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._hash_precision = hash_precision
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = Lock()
        self._hits: int = 0
        self._misses: int = 0

    def _compute_key(self, inputs: list[np.ndarray]) -> str:
        """Compute cache key from input tensors."""
        hasher = hashlib.sha256()

        for arr in inputs:
            # Round to reduce floating point noise
            rounded = np.round(arr, self._hash_precision)
            hasher.update(rounded.tobytes())
            hasher.update(str(arr.shape).encode())

        return hasher.hexdigest()[:16]

    def get(self, inputs: list[np.ndarray]) -> Optional[Any]:
        """Get cached result for inputs.

        Returns:
            Cached result if found and not expired, None otherwise
        """
        key = self._compute_key(inputs)

        with self._lock:
            if key in self._cache:
                entry = self._cache[key]

                if entry.is_expired:
                    del self._cache[key]
                    self._misses += 1
                    return None

                # Move to end (most recently used)
                self._cache.move_to_end(key)
                entry.access_count += 1
                entry.last_accessed = time.time()
                self._hits += 1

                logger.debug("cache_hit", key=key, age_s=round(entry.age_seconds, 1))
                return entry.value

            self._misses += 1
            return None

    def put(self, inputs: list[np.ndarray], value: Any) -> None:
        """Cache an inference result.

        Args:
            inputs: Input tensors (used to compute cache key)
            value: Inference result to cache
        """
        key = self._compute_key(inputs)

        with self._lock:
            # Evict if at capacity
            while len(self._cache) >= self._max_size:
                self._cache.popitem(last=False)

            self._cache[key] = CacheEntry(
                key=key,
                value=value,
                created_at=time.time(),
                ttl=self._ttl,
                last_accessed=time.time(),
            )

    def invalidate(self, inputs: list[np.ndarray]) -> bool:
        """Invalidate a specific cache entry."""
        key = self._compute_key(inputs)

        with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False

    def clear(self) -> int:
        """Clear all cache entries."""
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
            return count

    def evict_expired(self) -> int:
        """Remove all expired entries."""
        with self._lock:
            expired_keys = [
                key for key, entry in self._cache.items()
                if entry.is_expired
            ]
            for key in expired_keys:
                del self._cache[key]
            return len(expired_keys)

    def get_stats(self) -> dict:
        """Get cache statistics."""
        with self._lock:
            total = self._hits + self._misses
            return {
                "size": len(self._cache),
                "max_size": self._max_size,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / max(total, 1), 3),
                "ttl_seconds": self._ttl,
            }
