"""FastAPI route handlers for health, model info, loading, chat, and generation."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.app.schemas.api import (
    ChatRequest,
    GenerateRequest,
    GenerateResponse,
    GenerationParams,
    HealthResponse,
    ModelInfoResponse,
    ModelLoadRequest,
)
from backend.app.services.model_service import ModelNotLoadedError, ModelService

router = APIRouter(prefix="/api", tags=["language-model"])


def get_model_service(request: Request) -> ModelService:
    """Dependency retrieving the singleton ModelService from app state."""
    return request.app.state.model_service


@router.get("/health", response_model=HealthResponse)
async def health(service: ModelService = Depends(get_model_service)) -> HealthResponse:
    """Check whether the backend server and trained model are running."""
    return service.get_health()


@router.get("/model-info", response_model=ModelInfoResponse)
async def model_info(service: ModelService = Depends(get_model_service)) -> ModelInfoResponse:
    """Return architecture config, vocabulary size, parameter count, and checkpoints."""
    return service.get_model_info()


@router.post("/model/load", response_model=ModelInfoResponse)
async def load_model(
    payload: ModelLoadRequest,
    service: ModelService = Depends(get_model_service),
) -> ModelInfoResponse:
    """Load an available model checkpoint from disk."""
    try:
        return await service.load_model(
            checkpoint_path=payload.checkpoint_path,
            tokenizer_path=payload.tokenizer_path,
            device=payload.device,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load model checkpoint: {exc}",
        ) from exc


@router.post("/generate", response_model=GenerateResponse)
async def generate(
    payload: GenerateRequest,
    service: ModelService = Depends(get_model_service),
) -> GenerateResponse:
    """Generate text completion directly from a prompt with sampling controls."""
    params = GenerationParams(
        max_new_tokens=payload.max_new_tokens,
        temperature=payload.temperature,
        top_k=payload.top_k,
        top_p=payload.top_p,
        seed=payload.seed,
    )
    try:
        return await service.generate(
            prompt=payload.prompt,
            params=params,
            return_continuation_only=False,
        )
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Generation failed: {exc}",
        ) from exc


@router.post("/chat", response_model=GenerateResponse)
async def chat(
    payload: ChatRequest,
    service: ModelService = Depends(get_model_service),
) -> GenerateResponse:
    """Accept a chat message + optional history and return the model's continuation."""
    prompt = service.build_chat_prompt(payload.message, payload.history)
    try:
        return await service.generate(
            prompt=prompt,
            params=payload.params,
            return_continuation_only=True,
        )
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat generation failed: {exc}",
        ) from exc
