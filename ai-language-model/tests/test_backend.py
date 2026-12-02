"""Integration tests for the FastAPI backend using the real trained checkpoint."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.config import BackendSettings
from backend.app.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_backend_with_real_checkpoint_lifecycle() -> None:
    settings = BackendSettings(
        project_root=PROJECT_ROOT,
        checkpoints_dir=PROJECT_ROOT / "checkpoints",
        default_checkpoint="checkpoints/best_model.pt",
        default_tokenizer=None,
        device="cpu",
        cors_origins=["http://localhost:5173"],
        max_allowed_tokens=256,
        auto_load_on_startup=True,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["backend_running"] is True
        assert h_data["model_loaded"] is True
        assert h_data["device"] == "cpu"

        info = client.get("/api/model-info")
        assert info.status_code == 200
        i_data = info.json()
        assert i_data["loaded"] is True
        assert i_data["vocab_size"] == 360
        assert i_data["parameter_count"] == 847616
        assert len(i_data["available_checkpoints"]) >= 1

        gen = client.post(
            "/api/generate",
            json={
                "prompt": "Maya opened",
                "max_new_tokens": 20,
                "temperature": 0.7,
                "top_k": 20,
                "top_p": 0.9,
                "seed": 42,
            },
        )
        assert gen.status_code == 200
        g_data = gen.json()
        assert g_data["full_text"].startswith("Maya opened")
        assert g_data["tokens_generated"] > 0

        chat = client.post(
            "/api/chat",
            json={
                "message": "Leo repaired",
                "history": [],
                "params": {
                    "max_new_tokens": 20,
                    "temperature": 0.8,
                    "top_k": 30,
                    "top_p": 0.9,
                    "seed": 7,
                },
            },
        )
        assert chat.status_code == 200
        c_data = chat.json()
        assert len(c_data["response"].strip()) > 0
        assert c_data["checkpoint"] == "checkpoints/best_model.pt"

        # Reload another checkpoint explicitly
        reload_res = client.post(
            "/api/model/load",
            json={"checkpoint_path": "last_model.pt"},
        )
        assert reload_res.status_code == 200
        assert reload_res.json()["checkpoint_path"] == "checkpoints/last_model.pt"

        # Path traversal must be rejected
        bad_res = client.post(
            "/api/model/load",
            json={"checkpoint_path": "../../etc/passwd"},
        )
        assert bad_res.status_code == 400


def test_backend_unloaded_state_returns_503() -> None:
    settings = BackendSettings(
        project_root=PROJECT_ROOT,
        checkpoints_dir=PROJECT_ROOT / "checkpoints",
        default_checkpoint="checkpoints/best_model.pt",
        default_tokenizer=None,
        device="cpu",
        cors_origins=["http://localhost:5173"],
        max_allowed_tokens=256,
        auto_load_on_startup=False,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False

        res = client.post("/api/chat", json={"message": "Hello"})
        assert res.status_code == 503
