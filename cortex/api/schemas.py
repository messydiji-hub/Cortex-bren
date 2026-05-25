"""Pydantic schemas for API request/response validation."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Request schema for inference endpoint."""
    inputs: list[list[float]] = Field(
        ...,
        description="Input tensors as nested lists",
        min_length=1,
    )
    parameters: Optional[dict[str, Any]] = Field(
        default=None,
        description="Optional inference parameters",
    )


class PredictionResponse(BaseModel):
    """Response schema for inference endpoint."""
    outputs: list[list[float]] = Field(..., description="Model outputs")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")
    model: str = Field(..., description="Model name")
    batch_size: int = Field(..., description="Batch size processed")
    cached: bool = Field(default=False, description="Whether result was cached")


class ModelInfo(BaseModel):
    """Model information schema."""
    name: str
    format: str
    input_shapes: list[list[int]]
    output_shapes: list[list[int]]
    precision: str
    device: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str = "0.1.0"
    uptime_seconds: Optional[float] = None


class StatsResponse(BaseModel):
    """Engine statistics response."""
    model: Optional[str] = None
    device: str = "cpu"
    precision: str = "fp32"
    optimization_level: int = 0
    total_requests: int = 0
    metrics: dict[str, Any] = Field(default_factory=dict)
    memory: dict[str, Any] = Field(default_factory=dict)
