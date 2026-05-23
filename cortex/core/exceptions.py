"""Custom exception hierarchy for Cortex-bren."""


class CortexError(Exception):
    """Base exception for all Cortex-bren errors."""

    def __init__(self, message: str, code: str = "UNKNOWN"):
        self.message = message
        self.code = code
        super().__init__(message)


class ModelLoadError(CortexError):
    """Raised when a model fails to load."""

    def __init__(self, path: str, reason: str):
        super().__init__(
            f"Failed to load model from {path}: {reason}",
            code="MODEL_LOAD_ERROR",
        )


class InferenceError(CortexError):
    """Raised when inference fails."""

    def __init__(self, reason: str):
        super().__init__(
            f"Inference failed: {reason}",
            code="INFERENCE_ERROR",
        )


class DeviceError(CortexError):
    """Raised when GPU/device operations fail."""

    def __init__(self, device: str, reason: str):
        super().__init__(
            f"Device {device} error: {reason}",
            code="DEVICE_ERROR",
        )


class CacheError(CortexError):
    """Raised when cache operations fail."""

    def __init__(self, reason: str):
        super().__init__(
            f"Cache error: {reason}",
            code="CACHE_ERROR",
        )


class AuthenticationError(CortexError):
    """Raised when authentication fails."""

    def __init__(self, reason: str = "Invalid credentials"):
        super().__init__(reason, code="AUTH_ERROR")


class RateLimitError(CortexError):
    """Raised when rate limit is exceeded."""

    def __init__(self, limit: int, window: float):
        super().__init__(
            f"Rate limit exceeded: {limit} requests per {window}s",
            code="RATE_LIMIT_ERROR",
        )


class OrchestrationError(CortexError):
    """Raised when orchestration fails."""

    def __init__(self, reason: str):
        super().__init__(
            f"Orchestration error: {reason}",
            code="ORCHESTRATION_ERROR",
        )
