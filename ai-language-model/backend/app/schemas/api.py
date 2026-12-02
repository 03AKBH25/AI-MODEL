"""Request and response schemas for the local AI language model API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class GenerationParams(BaseModel):
    """Sampling and length parameters forwarded to InferenceEngine."""

    max_new_tokens: int = Field(default=100, ge=1, le=512)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: int | None = Field(default=40, ge=1, le=1000)
    top_p: float | None = Field(default=0.9, gt=0.0, le=1.0)
    seed: int | None = Field(default=None)


class ChatHistoryItem(BaseModel):
    """Single historical turn sent from the frontend."""

    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class ChatRequest(BaseModel):
    """Payload for POST /api/chat."""

    message: str = Field(..., min_length=1, max_length=4000)
    history: list[ChatHistoryItem] = Field(default_factory=list)
    params: GenerationParams = Field(default_factory=GenerationParams)


class GenerateRequest(BaseModel):
    """Payload for POST /api/generate."""

    prompt: str = Field(..., max_length=4000)
    max_new_tokens: int = Field(default=100, ge=1, le=512)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: int | None = Field(default=40, ge=1, le=1000)
    top_p: float | None = Field(default=0.9, gt=0.0, le=1.0)
    seed: int | None = Field(default=None)


class GenerateResponse(BaseModel):
    """Generated text response returned by /api/chat and /api/generate."""

    prompt: str
    response: str
    full_text: str
    tokens_generated: int
    duration_ms: float
    checkpoint: str
    device: str


class CheckpointInfo(BaseModel):
    """Metadata for a checkpoint file available on disk."""

    name: str
    path: str
    size_bytes: int


class ModelLoadRequest(BaseModel):
    """Payload for POST /api/model/load."""

    checkpoint_path: str = Field(..., min_length=1)
    tokenizer_path: str | None = None
    device: str | None = None


class ModelInfoResponse(BaseModel):
    """Current model architecture, checkpoint metadata, and available checkpoints."""

    loaded: bool
    checkpoint_path: str | None
    checkpoint_step: int | None
    best_val_loss: float | None
    device: str | None
    tokenizer_type: str | None
    vocab_size: int | None
    parameter_count: int | None
    architecture: dict[str, Any] | None
    available_checkpoints: list[CheckpointInfo]


class HealthResponse(BaseModel):
    """Response for GET /api/health."""

    status: Literal["ok", "degraded"]
    backend_running: bool
    model_loaded: bool
    device: str | None
    checkpoint: str | None
    generating: bool
