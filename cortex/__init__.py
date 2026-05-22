"""
🧠 Cortex-bren — High-performance AI inference optimization platform.

Build, deploy, and scale ML models with intelligent batching,
caching, and multi-GPU orchestration.
"""

__version__ = "0.1.0"
__author__ = "Cortex Team"

from cortex.core.engine import CortexEngine
from cortex.core.config import CortexConfig
from cortex.core.exceptions import CortexError

__all__ = ["CortexEngine", "CortexConfig", "CortexError"]
