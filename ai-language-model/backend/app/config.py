"""Environment-driven configuration for the FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / "backend" / ".env")


@dataclass(frozen=True)
class BackendSettings:
    """Backend runtime settings loaded from environment variables."""

    project_root: Path
    checkpoints_dir: Path
    default_checkpoint: str
    default_tokenizer: str | None
    device: str
    cors_origins: list[str]
    max_allowed_tokens: int
    auto_load_on_startup: bool

    @classmethod
    def from_env(cls) -> BackendSettings:
        root = Path(os.getenv("MODEL_PROJECT_ROOT", str(PROJECT_ROOT))).resolve()
        ckpt_dir = Path(os.getenv("CHECKPOINTS_DIR", str(root / "checkpoints"))).resolve()
        default_ckpt = os.getenv("MODEL_CHECKPOINT_PATH", "checkpoints/best_model.pt")
        default_tok = os.getenv("MODEL_TOKENIZER_PATH") or None
        device = os.getenv("MODEL_DEVICE", "auto")
        origins_raw = os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
        )
        cors_origins = [o.strip() for o in origins_raw.split(",") if o.strip()]
        max_tokens = int(os.getenv("MAX_ALLOWED_TOKENS", "512"))
        auto_load = os.getenv("AUTO_LOAD_MODEL", "true").lower() in {"1", "true", "yes"}

        return cls(
            project_root=root,
            checkpoints_dir=ckpt_dir,
            default_checkpoint=default_ckpt,
            default_tokenizer=default_tok,
            device=device,
            cors_origins=cors_origins,
            max_allowed_tokens=max_tokens,
            auto_load_on_startup=auto_load,
        )
