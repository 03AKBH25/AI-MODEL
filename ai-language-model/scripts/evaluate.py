"""CLI script to evaluate a saved checkpoint on train/validation splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.model_config import GenerationConfig
from data import load_encoded_corpus
from evaluation import evaluate_model
from inference import InferenceEngine
from training import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained LM checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints" / "best_model.pt"),
        help="Path to saved checkpoint.",
    )
    parser.add_argument(
        "--train-tokens",
        type=str,
        default=str(PROJECT_ROOT / "data" / "processed" / "train.npy"),
    )
    parser.add_argument(
        "--val-tokens",
        type=str,
        default=str(PROJECT_ROOT / "data" / "processed" / "val.npy"),
    )
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, meta = load_checkpoint(args.checkpoint, device="cpu")
    engine = InferenceEngine.from_checkpoint(args.checkpoint, device=args.device)
    train_tokens = load_encoded_corpus(args.train_tokens)
    val_tokens = load_encoded_corpus(args.val_tokens)

    report = evaluate_model(
        engine=engine,
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        prompts=["Maya opened", "Leo repaired", "At dawn,"],
        history=meta.get("history", []),
        batch_size=16,
        num_batches=10,
        gen_config=GenerationConfig(max_new_tokens=60, temperature=0.8, top_k=30, top_p=0.9, seed=42),
    )
    print(f"Checkpoint step  : {meta.get('step')}")
    print(f"Train loss / PPL : {report['train_loss']:.4f} / {report['train_perplexity']:.2f}")
    print(f"Val   loss / PPL : {report['val_loss']:.4f} / {report['val_perplexity']:.2f}")
    print(f"Overfitting      : {report['overfitting']['status']} ({report['overfitting']['advice']})")
    for sample in report["samples"]:
        print(f"\n[Prompt]: {sample['prompt']!r}\n[Output]: {sample['output']}")


if __name__ == "__main__":
    main()
