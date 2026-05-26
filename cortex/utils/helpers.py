"""Helper functions for Cortex-bren."""

from __future__ import annotations

import hashlib
import time
from functools import wraps
from typing import Any, Callable, TypeVar

import numpy as np

F = TypeVar("F", bound=Callable[..., Any])


def timer(func: F) -> F:
    """Decorator to time function execution."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = (time.perf_counter() - start) * 1000
        print(f"{func.__name__} took {elapsed:.2f}ms")
        return result
    return wrapper


def hash_tensor(tensor: np.ndarray, precision: int = 6) -> str:
    """Compute hash of a numpy tensor.

    Args:
        tensor: Input tensor
        precision: Decimal places to round before hashing

    Returns:
        Hex hash string
    """
    rounded = np.round(tensor, precision)
    return hashlib.sha256(rounded.tobytes()).hexdigest()[:16]


def format_bytes(size_bytes: int) -> str:
    """Format bytes to human readable string."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} PB"


def format_latency(ms: float) -> str:
    """Format latency to human readable string."""
    if ms < 1:
        return f"{ms*1000:.1f}us"
    elif ms < 1000:
        return f"{ms:.1f}ms"
    else:
        return f"{ms/1000:.2f}s"


def validate_shape(actual: tuple, expected: tuple) -> bool:
    """Validate tensor shape against expected shape.

    Allows None dimensions to be wildcards.
    """
    if len(actual) != len(expected):
        return False

    for a, e in zip(actual, expected):
        if e is not None and a != e:
            return False

    return True
