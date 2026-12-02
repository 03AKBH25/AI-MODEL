# Build Your Own Decoder-Only Transformer Language Model (From Scratch)

A clean, modular, educational implementation of an autoregressive **decoder-only Transformer** language model built from scratch in **PyTorch**—no pretrained weights and no external LLM APIs.

Designed to train comfortably on modest hardware (**4GB VRAM GPU** such as NVIDIA GTX 1650 or **CPU fallback**).

## Project Structure

```text
ai-language-model/
├── config/          # ModelConfig, TrainConfig, GenerationConfig + param estimator
├── data/            # Cleaning, train/val split, Dataset, memory-efficient batching
├── tokenizer/       # CharTokenizer and byte-level BPETokenizer from scratch
├── model/           # CausalSelfAttention, FeedForward, TransformerBlock, LM head
├── training/        # AdamW, warmup+cosine LR schedule, AMP/CPU Trainer, checkpoints
├── inference/       # Autoregressive generator with temperature, top-k, top-p
├── evaluation/      # Loss, perplexity, overfitting detector, sample evaluation
├── scripts/         # CLI entrypoints: train.py, generate.py, evaluate.py
├── tests/           # Pytest unit & end-to-end tests
├── checkpoints/     # Saved model checkpoints (best_model.pt, last_model.pt)
├── logs/            # Training metrics CSV and loss_curve.png
├── backend/         # FastAPI REST API wrapping the local InferenceEngine
├── frontend/        # React + TypeScript + Tailwind CSS + Lucide GUI ("My AI")
├── DEVELOPMENT_LOG.md
└── requirements.txt
```

## Initial Tiny Model Configuration

Tuned for 4GB VRAM / 16GB RAM:
- **Context length (`block_size`)**: `128` (or `64` for very small sample datasets)
- **Embedding width (`d_model`)**: `128`
- **Attention heads (`n_head`)**: `4` (`head_dim = 32`)
- **Decoder blocks (`n_layer`)**: `4`
- **Feed-forward hidden width (`d_ff`)**: `512`
- **Weight tying**: Token embeddings and output `lm_head` share weights
- **Micro-batch size**: `16` (with optional `gradient_accumulation_steps=2`)
- **Mixed precision**: Automatic FP16 + `GradScaler` when CUDA is available; clean FP32 fallback on CPU

## Setup

```powershell
# Activate the project virtual environment
.\.venv\Scripts\Activate.ps1

# If CUDA PyTorch wheels are needed on your network:
# uv pip install torch --index-url https://download.pytorch.org/whl/cu126
```

## Quickstart

### 1. Run Unit Tests
```powershell
python -m pytest -v
```

### 2. Train on the Sample Dataset (or your own `.txt` / `.csv`)
```powershell
python scripts/train.py --tokenizer bpe --vocab-size 360 --block-size 64 --max-steps 250
```

### 3. Generate Text from Saved Checkpoint
```powershell
python scripts/generate.py --prompt "Maya opened" --temperature 0.8 --top-k 30 --top-p 0.9 --seed 42
```

Interactive mode:
```powershell
python scripts/generate.py --interactive
```

### 4. Evaluate Checkpoint
```powershell
python scripts/evaluate.py
```

### 5. Launch the Web GUI ("My AI")

Terminal 1 — FastAPI Backend:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 — React + Vite Frontend:
```powershell
npm.cmd --prefix frontend run dev -- --host 127.0.0.1 --port 5173
```

Then open `http://127.0.0.1:5173` in your browser.

