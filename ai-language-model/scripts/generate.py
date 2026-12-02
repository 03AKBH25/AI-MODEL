"""CLI script to generate text autoregressively from a trained checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.model_config import GenerationConfig
from inference import InferenceEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from a trained LM checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints" / "best_model.pt"),
        help="Path to model checkpoint (.pt).",
    )
    parser.add_argument("--prompt", type=str, default="Maya smiled", help="Input prompt text.")
    parser.add_argument("--max-new-tokens", type=int, default=80, help="Maximum tokens to generate.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (0 = greedy).")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling cutoff (0 disables).")
    parser.add_argument("--top-p", type=float, default=0.9, help="Nucleus top-p cutoff.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cuda', or 'cpu'.")
    parser.add_argument("--interactive", action="store_true", help="Enter interactive prompt loop.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = InferenceEngine.from_checkpoint(args.checkpoint, device=args.device)
    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        top_p=args.top_p,
        seed=args.seed,
    )

    if not args.interactive:
        output = engine.generate(args.prompt, config=gen_cfg)
        print(output)
        return

    print("Interactive prompt mode (type 'exit' or 'quit' to stop).")
    while True:
        try:
            prompt = input("\nPrompt> ")
        except EOFError:
            break
        if prompt.strip().lower() in {"exit", "quit"}:
            break
        output = engine.generate(prompt, config=gen_cfg)
        print(f"\nGenerated:\n{output}")


if __name__ == "__main__":
    main()
