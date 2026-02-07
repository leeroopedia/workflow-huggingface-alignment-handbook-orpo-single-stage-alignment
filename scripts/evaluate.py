#!/usr/bin/env python3
"""Evaluate an ORPO-trained model.

Provides a lightweight evaluation harness that loads a trained checkpoint
and runs generation on a few sample prompts so users can spot-check quality.

For rigorous evaluation, use external benchmarks:
  - MT-Bench:    https://github.com/lm-sys/FastChat
  - AlpacaEval:  https://github.com/tatsu-lab/alpaca_eval

Usage:
    python scripts/evaluate.py \\
        --model_path outputs/qwen2-0.5b-orpo \\
        --prompt "Explain the difference between SFT and RLHF."

    python scripts/evaluate.py \\
        --model_path outputs/qwen2-0.5b-orpo \\
        --interactive
"""

import argparse
import logging
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

DEFAULT_PROMPTS = [
    "Explain what ORPO is in simple terms.",
    "What are the advantages of single-stage alignment over two-stage pipelines?",
    "Write a short Python function that reverses a string.",
]


def generate(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int = 256,
) -> str:
    """Generate a response for a single prompt."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )

    # Decode only the generated tokens
    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the trained ORPO model checkpoint.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single prompt to evaluate. If omitted, uses default prompts.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Enter interactive mode for continuous prompting.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=256,
        help="Maximum number of tokens to generate (default: 256).",
    )
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
        help="Model dtype (default: bfloat16).",
    )
    args = parser.parse_args()

    logger.info("Loading model from %s", args.model_path)
    torch_dtype = getattr(torch, args.torch_dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    model.eval()
    logger.info("Model loaded successfully.")

    if args.interactive:
        print("\n=== Interactive Evaluation (type 'quit' to exit) ===\n")
        while True:
            prompt = input("You: ").strip()
            if prompt.lower() in ("quit", "exit", "q"):
                break
            if not prompt:
                continue
            response = generate(model, tokenizer, prompt, args.max_new_tokens)
            print(f"\nAssistant: {response}\n")
    else:
        prompts = [args.prompt] if args.prompt else DEFAULT_PROMPTS
        for i, prompt in enumerate(prompts, 1):
            print(f"\n{'='*60}")
            print(f"Prompt {i}: {prompt}")
            print(f"{'='*60}")
            response = generate(model, tokenizer, prompt, args.max_new_tokens)
            print(f"Response: {response}")

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
