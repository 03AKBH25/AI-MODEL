# Development Log

## 1. Environment & Hardware Baseline
- **OS**: Windows 11
- **CPU**: Intel Core i5-1240P
- **GPU**: NVIDIA GeForce GTX 1650 (4096 MiB VRAM, Driver `621.24`, CUDA `13.5` in `nvidia-smi`)
- **System RAM**: 16 GB
- **Python**: `3.13.13` in isolated `.venv` (`ai-language-model/.venv`)
- **Installed Stack**: `torch==2.15.0+cpu`, `numpy==2.5.5`, `pandas==3.1.2`, `matplotlib==3.11.2`, `pytest==9.2.0`
- **Network / CUDA Note**: Downloading CUDA wheels from `https://download.pytorch.org/whl/cu126/` failed on this machine due to TLS certificate verification (`self-signed certificate in certificate chain`), whereas `pypi.org` verified cleanly and installed `torch==2.15.0+cpu`. The codebase automatically supports CUDA + FP16 AMP when a CUDA-enabled PyTorch build is installed, and falls back cleanly to CPU (`device="cpu"`, `amp=False`).

## 2. Initial Model Configuration Decision
To fit comfortably within 4GB VRAM (or train smoothly on CPU):
- **Architecture**: Decoder-only Transformer (`DecoderOnlyTransformer`, `847,616` parameters with BPE `vocab_size=360`)
- **Context length (`block_size`)**: `128` default (`64` used on the 9.1 KB sample corpus so validation split has plenty of windows)
- **Embedding width (`d_model`)**: `128`
- **Attention heads (`n_head`)**: `4` (`head_dim = 32`)
- **Decoder blocks (`n_layer`)**: `4`
- **Feed-forward hidden width (`d_ff`)**: `512`
- **Weight tying**: Enabled (`lm_head.weight = token_emb.weight`)
- **Memory-efficient training**: Dataset kept in CPU RAM (`int64` tensor); only `(batch_size, block_size)` micro-batches transferred to device, with `gradient_accumulation_steps`, `optimizer.zero_grad(set_to_none=True)`, and CUDA-only FP16 `GradScaler`.

## 3. Completed Modules & Verification
- [x] **Configuration (`config/model_config.py`)**: Validated dataclasses + analytical parameter estimator.
- [x] **Module 2: Tokenizers (`tokenizer/base.py`, `tokenizer/char_tokenizer.py`, `tokenizer/bpe_tokenizer.py`)**: Character-level tokenizer and byte-level BPE tokenizer from scratch with JSON persistence.
- [x] **Module 1: Data Processing (`data/dataset.py`)**: `.txt`, `.csv` (Pandas), and optional Hugging Face `datasets` loading, NFKC cleaning, sequential train/val split, `LanguageModelDataset`, and `get_random_batch`.
- [x] **Module 3: Transformer Architecture (`model/attention.py`, `model/layers.py`, `model/transformer.py`)**: Token + positional embeddings, explicit Q/K/V scaled dot-product multi-head causal self-attention, Pre-LN residual blocks, GELU FFN, weight-tied output head, and GPT-style weight initialization.
- [x] **Module 4: Training Pipeline (`training/scheduler.py`, `training/checkpoint.py`, `training/trainer.py`)**: AdamW (weight decay only on 2D+ matrices), linear warmup + cosine decay, gradient clipping, checkpoint save/reload, CSV logging, and Matplotlib loss plot.
- [x] **Module 5: Inference Engine (`inference/generator.py`)**: Checkpoint reloading, sliding context window, greedy/temperature/top-k/top-p sampling, and seeded reproducibility.
- [x] **Module 6: Evaluation (`evaluation/metrics.py`)**: Train/val loss, perplexity, overfitting diagnostics, and qualitative sample generation.
- [x] **Automated Tests (`tests/`)**: All `21` pytest tests pass.

## 4. Baseline Training Run (`data/raw/sample_corpus.txt`)
- **Tokenizer**: `BPETokenizer` (`vocab_size=360`)
- **Tokens**: `train=4,684`, `val=557`
- **Model**: `DecoderOnlyTransformer` (`847,616` params, `block_size=64`, `n_layer=4`, `n_head=4`, `d_model=128`, `d_ff=512`)
- **Training**: `250` steps on CPU (`58.1s`)
  - Step 1: `train_loss=5.9099`, `val_loss=5.9051`, `val_ppl=366.89` (matches theoretical uniform guess $\ln(360) \approx 5.886$)
  - Step 250: `train_loss=2.9992`, `val_loss=3.8595`, `val_ppl=47.44`
- **Artifacts Saved**:
  - `checkpoints/best_model.pt` and `checkpoints/last_model.pt`
  - `tokenizer/artifacts/bpe_tokenizer.json`
  - `logs/training_metrics.csv` and `logs/loss_curve.png`

## 5. Step 2: FastAPI Backend & React GUI
- **Backend (`backend/`)**:
  - `backend/app/config.py`: Env-var settings (`MODEL_CHECKPOINT_PATH`, `MODEL_DEVICE`, `CORS_ORIGINS`, `MAX_ALLOWED_TOKENS`, `AUTO_LOAD_MODEL`).
  - `backend/app/services/model_service.py`: Isolated `ModelService` wrapping Step 1's `InferenceEngine` and `load_checkpoint` with `asyncio.Lock` serialization (preventing concurrent GPU OOM) and `asyncio.to_thread` offloading.
  - `backend/app/routes/api.py`: `GET /api/health`, `GET /api/model-info`, `POST /api/chat`, `POST /api/generate`, and `POST /api/model/load`.
- **Frontend (`frontend/`)**:
  - React + TypeScript + Tailwind CSS + Lucide React (`Sidebar`, `StatusBar`, `WelcomeScreen`, `MessageBubble` with fenced code block rendering & copy buttons, `ChatInput`, `SettingsPanel` with sampling sliders & checkpoint switcher).
  - Verified with `pytest` (`tests/test_backend.py` + all Step 1 tests) and `vitest` (`src/test/ChatPage.test.tsx`) + `tsc -b && vite build`.

## 6. Outstanding Issues / Next Steps
- **CUDA Wheels**: To run training/inference on the GTX 1650 GPU instead of CPU fallback, install CUDA PyTorch wheels (`uv pip install torch --index-url https://download.pytorch.org/whl/cu126`) on a network/environment where `download.pytorch.org` TLS verification succeeds.
- **Larger Corpus**: The sample corpus (`9.16 KB`) is intentionally tiny for quick end-to-end verification; training on a larger clean text dataset (e.g., 1–10 MB of stories/books) with `max_steps=2000+` will produce much richer and more fluent generations.
