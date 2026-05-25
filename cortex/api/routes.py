"""API routes for Cortex-bren inference endpoints."""

from __future__ import annotations

from typing import Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request

from cortex.api.schemas import (
    PredictionRequest,
    PredictionResponse,
    ModelInfo,
    HealthResponse,
    StatsResponse,
)
from cortex.core.engine import CortexEngine
from cortex.core.exceptions import InferenceError, AuthenticationError

router = APIRouter()


async def get_engine(request: Request) -> CortexEngine:
    """Dependency to get the inference engine."""
    engine = request.app.state.engine
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return engine


async def verify_auth(request: Request) -> None:
    """Verify authentication token."""
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Missing authorization header")

    # Simple bearer token validation
    if not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid authorization format")

    # In production, validate against a proper auth system
    token = auth_header[7:]
    if not token or len(token) < 10:
        raise HTTPException(status_code=401, detail="Invalid token")


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    request: PredictionRequest,
    engine: CortexEngine = Depends(get_engine),
    _: None = Depends(verify_auth),
):
    """Run inference on input data.

    Accepts input tensors and returns model predictions
    with latency information.
    """
    try:
        # Convert to numpy
        inputs = [np.array(inp, dtype=np.float32) for inp in request.inputs]

        # Run inference
        result = engine.predict(inputs)

        return PredictionResponse(
            outputs=[out.tolist() for out in result.outputs],
            latency_ms=result.latency_ms,
            model=result.model_name,
            batch_size=result.batch_size,
            cached=result.cached,
        )

    except InferenceError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


@router.get("/model/info", response_model=ModelInfo)
async def model_info(
    engine: CortexEngine = Depends(get_engine),
    _: None = Depends(verify_auth),
):
    """Get information about the loaded model."""
    metadata = engine.model_metadata
    if metadata is None:
        raise HTTPException(status_code=503, detail="No model loaded")

    return ModelInfo(
        name=metadata.name,
        format=metadata.format.value,
        input_shapes=metadata.input_shapes,
        output_shapes=metadata.output_shapes,
        precision=metadata.precision,
        device=metadata.device,
    )


@router.get("/stats", response_model=StatsResponse)
async def stats(
    engine: CortexEngine = Depends(get_engine),
    _: None = Depends(verify_auth),
):
    """Get engine statistics and metrics."""
    return StatsResponse(**engine.get_stats())
