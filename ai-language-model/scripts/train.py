"""CLI script to train the from-scratch decoder-only Transformer language model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly as `python scripts/train.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.model_config import GenerationConfig, ModelConfig, TrainConfig
from data import clean_text, encode_corpus, load_csv_column, load_text_file, train_val_split
from evaluation import evaluate_model
from inference import InferenceEngine
from model import DecoderOnlyTransformer
from tokenizer import BPETokenizer, CharTokenizer
from training import Trainer, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny Transformer LM from scratch.")
    parser.add_argument(
        "--data",
        type=str,
        default=str(PROJECT_ROOT / "data" / "raw" / "sample_corpus.txt"),
        help="Path to input .txt or .csv corpus.",
    )
    parser.add_argument("--csv-column", type=str, default="text", help="Column name if --data is CSV.")
    parser.add_argument(
        "--tokenizer",
        choices=["char", "bpe"],
        default="bpe",
        help="Tokenizer type to build from scratch.",
    )
    parser.add_argument("--vocab-size", type=int, default=420, help="Target vocab size for BPE.")
    parser.add_argument("--block-size", type=int, default=128, help="Context window length.")
    parser.add_argument("--n-layer", type=int, default=4, help="Number of Transformer blocks.")
    parser.add_argument("--n-head", type=int, default=4, help="Number of attention heads.")
    parser.add_argument("--d-model", type=int, default=128, help="Embedding/hidden dimension.")
    parser.add_argument("--d-ff", type=int, default=512, help="Feed-forward hidden dimension.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout probability.")
    parser.add_argument("--batch-size", type=int, default=16, help="Micro-batch size.")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps.")
    parser.add_argument("--max-steps", type=int, default=400, help="Total optimization steps.")
    parser.add_argument("--lr", type=float, default=6e-4, help="Peak learning rate.")
    parser.add_argument("--eval-interval", type=int, default=50, help="Steps between evaluations.")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cuda', or 'cpu'.")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision even on CUDA.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)

    print(f"Loading dataset from: {data_path}")
    if data_path.suffix.lower() == ".csv":
        raw_text = load_csv_column(data_path, column=args.csv_column)
    else:
        raw_text = load_text_file(data_path)

    cleaned_text = clean_text(raw_text)
    train_text, val_text = train_val_split(cleaned_text, train_ratio=0.9)
    print(f"Corpus length: {len(cleaned_text):,} chars (train={len(train_text):,}, val={len(val_text):,})")

    tok_dir = PROJECT_ROOT / "tokenizer" / "artifacts"
    tok_dir.mkdir(parents=True, exist_ok=True)

    if args.tokenizer == "char":
        tokenizer = CharTokenizer.train(train_text)
        tok_type = "CharTokenizer"
        tok_path = tok_dir / "char_tokenizer.json"
    else:
        tokenizer = BPETokenizer.train(train_text, vocab_size=args.vocab_size, min_freq=2)
        tok_type = "BPETokenizer"
        tok_path = tok_dir / "bpe_tokenizer.json"

    tokenizer.save(tok_path)
    print(f"Trained {tok_type} | vocab_size={tokenizer.vocab_size} | saved to {tok_path}")

    processed_dir = PROJECT_ROOT / "data" / "processed"
    train_tokens = encode_corpus(train_text, tokenizer, save_path=processed_dir / "train.npy")
    val_tokens = encode_corpus(val_text, tokenizer, save_path=processed_dir / "val.npy")
    print(f"Encoded tokens: train={len(train_tokens):,}, val={len(val_tokens):,}")

    effective_block_size = min(args.block_size, max(16, len(val_tokens) - 2))
    if effective_block_size != args.block_size:
        print(
            f"Note: Reduced block_size from {args.block_size} to {effective_block_size} "
            "to fit validation split length."
        )

    model_cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=effective_block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        d_model=args.d_model,
        d_ff=args.d_ff,
        dropout=args.dropout,
    )
    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        min_lr=args.lr * 0.1,
        warmup_steps=min(50, max(5, args.max_steps // 10)),
        eval_interval=args.eval_interval,
        eval_batches=10,
        save_interval=max(args.eval_interval, args.max_steps // 2),
        use_amp=not args.no_amp,
        device=args.device,
        seed=args.seed,
        checkpoint_dir=str(PROJECT_ROOT / "checkpoints"),
        log_dir=str(PROJECT_ROOT / "logs"),
    )

    device = resolve_device(train_cfg.device)
    model = DecoderOnlyTransformer(model_cfg)
    print(
        f"Initialized DecoderOnlyTransformer | params={model.count_parameters():,} | "
        f"device={device} | amp={train_cfg.use_amp and device.type == 'cuda'}"
    )

    trainer = Trainer(
        model=model,
        model_config=model_cfg,
        train_config=train_cfg,
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        tokenizer_type=tok_type,
        tokenizer_path=str(tok_path.relative_to(PROJECT_ROOT)),
    )
    summary = trainer.train(verbose=True)

    print("\n--- Training Summary ---")
    print(f"Best val_loss : {summary['best_val_loss']:.4f}")
    print(f"Best ckpt     : {summary['best_checkpoint']}")
    print(f"Metrics CSV   : {summary['metrics_csv']}")
    print(f"Loss curve    : {summary['loss_plot']}")

    engine = InferenceEngine.from_checkpoint(summary["best_checkpoint"], device=args.device)
    report = evaluate_model(
        engine=engine,
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        prompts=["Maya opened", "In the morning"],
        history=summary["history"],
        batch_size=args.batch_size,
        num_batches=10,
        gen_config=GenerationConfig(max_new_tokens=60, temperature=0.8, top_k=30, top_p=0.9, seed=42),
    )

    print("\n--- Evaluation Report ---")
    print(f"Train loss: {report['train_loss']:.4f} | Train PPL: {report['train_perplexity']:.2f}")
    print(f"Val   loss: {report['val_loss']:.4f} | Val   PPL: {report['val_perplexity']:.2f}")
    print(f"Overfitting check: {report['overfitting']['status']} - {report['overfitting']['advice']}")
    for sample in report["samples"]:
        print(f"\n[Prompt]: {sample['prompt']!r}\n[Generated]: {sample['output']}")


if __name__ == "__main__":
    main()
