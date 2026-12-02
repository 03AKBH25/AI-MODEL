"""Thread-safe, VRAM-safe model manager wrapping Step 1's InferenceEngine."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from backend.app.config import BackendSettings
from backend.app.schemas.api import (
    ChatHistoryItem,
    CheckpointInfo,
    GenerateResponse,
    GenerationParams,
    HealthResponse,
    ModelInfoResponse,
)
from config.model_config import GenerationConfig
from inference.generator import InferenceEngine, load_tokenizer_by_type
from training.checkpoint import load_checkpoint
from training.trainer import resolve_device


class ModelNotLoadedError(RuntimeError):
    """Raised when generation is requested before a checkpoint is loaded."""


class ModelService:
    """Manages lifecycle, checkpoint switching, and serialized inference."""

    def __init__(self, settings: BackendSettings) -> None:
        self.settings = settings
        self._lock = asyncio.Lock()
        self._engine: InferenceEngine | None = None
        self._checkpoint_meta: dict[str, Any] = {}
        self._checkpoint_rel_path: str | None = None
        self._is_generating: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    def _resolve_safe_path(self, raw_path: str, base_dir: Path) -> Path:
        """Resolve a user-supplied path safely within project_root/checkpoints_dir."""
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            # Allow bare filename like "best_model.pt" or relative "checkpoints/best_model.pt"
            in_ckpt_dir = (self.settings.checkpoints_dir / candidate).resolve()
            if in_ckpt_dir.exists():
                candidate = in_ckpt_dir
            else:
                candidate = (base_dir / candidate).resolve()
        else:
            candidate = candidate.resolve()

        allowed_roots = (self.settings.project_root.resolve(), self.settings.checkpoints_dir.resolve())
        if not any(candidate == root or root in candidate.parents for root in allowed_roots):
            raise ValueError(f"Access denied outside project workspace: {raw_path}")
        return candidate

    def list_checkpoints(self) -> list[CheckpointInfo]:
        """List available `.pt` checkpoint files in the configured checkpoints directory."""
        ckpt_dir = self.settings.checkpoints_dir
        if not ckpt_dir.exists():
            return []
        items: list[CheckpointInfo] = []
        for path in sorted(ckpt_dir.glob("*.pt")):
            try:
                rel = str(path.relative_to(self.settings.project_root)).replace("\\", "/")
            except ValueError:
                rel = str(path)
            items.append(
                CheckpointInfo(
                    name=path.name,
                    path=rel,
                    size_bytes=path.stat().st_size,
                )
            )
        return items

    def _load_sync(
        self,
        checkpoint_path: str,
        tokenizer_path: str | None = None,
        device: str | None = None,
    ) -> ModelInfoResponse:
        ckpt_file = self._resolve_safe_path(checkpoint_path, self.settings.project_root)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

        resolved_device = resolve_device(device or self.settings.device)
        model, meta = load_checkpoint(ckpt_file, device=resolved_device)

        tok_type = meta["tokenizer_type"]
        raw_tok_path = tokenizer_path or meta["tokenizer_path"]
        tok_file = self._resolve_safe_path(raw_tok_path, self.settings.project_root)
        if not tok_file.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {tok_file}")

        tokenizer = load_tokenizer_by_type(tok_type, tok_file)
        engine = InferenceEngine(model=model, tokenizer=tokenizer, device=resolved_device)

        self._engine = engine
        self._checkpoint_meta = meta
        try:
            self._checkpoint_rel_path = str(
                ckpt_file.relative_to(self.settings.project_root)
            ).replace("\\", "/")
        except ValueError:
            self._checkpoint_rel_path = str(ckpt_file)

        return self.get_model_info()

    async def load_model(
        self,
        checkpoint_path: str,
        tokenizer_path: str | None = None,
        device: str | None = None,
    ) -> ModelInfoResponse:
        """Load or swap the active model checkpoint under the inference lock."""
        async with self._lock:
            return await asyncio.to_thread(
                self._load_sync, checkpoint_path, tokenizer_path, device
            )

    def get_health(self) -> HealthResponse:
        return HealthResponse(
            status="ok" if self.is_loaded else "degraded",
            backend_running=True,
            model_loaded=self.is_loaded,
            device=str(self._engine.device) if self._engine else None,
            checkpoint=self._checkpoint_rel_path,
            generating=self._is_generating,
        )

    def get_model_info(self) -> ModelInfoResponse:
        checkpoints = self.list_checkpoints()
        if not self._engine:
            return ModelInfoResponse(
                loaded=False,
                checkpoint_path=None,
                checkpoint_step=None,
                best_val_loss=None,
                device=None,
                tokenizer_type=None,
                vocab_size=None,
                parameter_count=None,
                architecture=None,
                available_checkpoints=checkpoints,
            )

        best_val = self._checkpoint_meta.get("best_val_loss")
        return ModelInfoResponse(
            loaded=True,
            checkpoint_path=self._checkpoint_rel_path,
            checkpoint_step=self._checkpoint_meta.get("step"),
            best_val_loss=float(best_val) if best_val is not None else None,
            device=str(self._engine.device),
            tokenizer_type=self._checkpoint_meta.get("tokenizer_type"),
            vocab_size=self._engine.tokenizer.vocab_size,
            parameter_count=self._engine.model.count_parameters(),
            architecture=self._engine.model.config.to_dict(),
            available_checkpoints=checkpoints,
        )

    @staticmethod
    def build_chat_prompt(message: str, history: list[ChatHistoryItem]) -> str:
        """Build a clean text prompt from recent turns without synthetic unseen tags."""
        recent = history[-4:] if history else []
        parts = [turn.content.strip() for turn in recent if turn.content.strip()]
        parts.append(message.strip())
        return "\n".join(parts)

    def _generate_sync(
        self,
        prompt: str,
        params: GenerationParams,
        return_continuation_only: bool,
    ) -> GenerateResponse:
        if self._engine is None:
            raise ModelNotLoadedError(
                "No model checkpoint is loaded. Call POST /api/model/load first."
            )

        capped_tokens = min(params.max_new_tokens, self.settings.max_allowed_tokens)
        gen_cfg = GenerationConfig(
            max_new_tokens=capped_tokens,
            temperature=params.temperature,
            top_k=params.top_k,
            top_p=params.top_p,
            seed=params.seed,
        )

        prompt_ids = self._engine.tokenizer.encode(prompt)
        t0 = time.perf_counter()
        full_text = self._engine.generate(prompt, config=gen_cfg)
        duration_ms = (time.perf_counter() - t0) * 1000.0

        full_ids = self._engine.tokenizer.encode(full_text)
        tokens_generated = max(0, len(full_ids) - len(prompt_ids))

        if return_continuation_only:
            if full_text.startswith(prompt):
                response_text = full_text[len(prompt) :].lstrip("\n")
            else:
                response_text = full_text
            if not response_text.strip():
                response_text = full_text
        else:
            response_text = full_text

        return GenerateResponse(
            prompt=prompt,
            response=response_text,
            full_text=full_text,
            tokens_generated=tokens_generated,
            duration_ms=round(duration_ms, 2),
            checkpoint=self._checkpoint_rel_path or "",
            device=str(self._engine.device),
        )

    async def generate(
        self,
        prompt: str,
        params: GenerationParams,
        return_continuation_only: bool = False,
    ) -> GenerateResponse:
        """Serialize inference with an async lock and offload compute to a worker thread."""
        async with self._lock:
            self._is_generating = True
            try:
                return await asyncio.to_thread(
                    self._generate_sync, prompt, params, return_continuation_only
                )
            finally:
                self._is_generating = False
