"""FastAPI server for Cortex-bren inference platform."""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from cortex.api.routes import router as inference_router
from cortex.api.middleware import RateLimitMiddleware, LoggingMiddleware
from cortex.core.config import CortexConfig
from cortex.core.logger import get_logger

logger = get_logger(__name__)


def create_app(config: Optional[CortexConfig] = None) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        config: Optional Cortex configuration

    Returns:
        Configured FastAPI app
    """
    config = config or CortexConfig()

    app = FastAPI(
        title="Cortex-bren",
        description="High-performance AI inference optimization platform",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Custom middleware
    app.add_middleware(RateLimitMiddleware, limit=config.server.rate_limit_rpm)
    app.add_middleware(LoggingMiddleware)

    # Routes
    app.include_router(inference_router, prefix="/v1")

    # Health check
    @app.get("/health")
    async def health():
        return {"status": "healthy", "version": "0.1.0"}

    # Root
    @app.get("/")
    async def root():
        return {
            "name": "Cortex-bren",
            "version": "0.1.0",
            "docs": "/docs",
        }

    logger.info("app_created", host=config.server.host, port=config.server.port)
    return app
