"""FastAPI application entrypoint for the custom Transformer LM backend."""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root (containing `model/`, `tokenizer/`, `inference/`, etc.) is importable
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import BackendSettings
from backend.app.routes.api import router as api_router
from backend.app.services.model_service import ModelService

logger = logging.getLogger("my_ai_backend")


def create_app(settings: BackendSettings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_settings = settings or BackendSettings.from_env()
    service = ModelService(resolved_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model_service = service
        if resolved_settings.auto_load_on_startup:
            try:
                await service.load_model(
                    checkpoint_path=resolved_settings.default_checkpoint,
                    tokenizer_path=resolved_settings.default_tokenizer,
                    device=resolved_settings.device,
                )
                logger.info("Loaded default checkpoint: %s", resolved_settings.default_checkpoint)
            except FileNotFoundError:
                logger.warning(
                    "Default checkpoint '%s' not found at startup; waiting for /api/model/load.",
                    resolved_settings.default_checkpoint,
                )
        yield

    app = FastAPI(
        title="My AI - Local Transformer Backend",
        description="FastAPI wrapper around the from-scratch PyTorch decoder-only Transformer.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.model_service = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)
    return app


app = create_app()
