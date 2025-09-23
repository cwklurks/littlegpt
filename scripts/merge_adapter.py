#!/usr/bin/env python
"""Merge a LoRA adapter into base model weights."""

import argparse
from pathlib import Path

from peft import PeftModel
from transformers import AutoModelForCausalLM


def merge(base_model: str, adapter: str, output: str) -> None:
    adapter_path = Path(adapter)
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    base = AutoModelForCausalLM.from_pretrained(base_model)
    peft_model = PeftModel.from_pretrained(base, adapter_path)
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(output_dir)
    print(f"Merged model saved to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter weights")
    parser.add_argument("--base-model", required=True, help="Base model id or path")
    parser.add_argument("--adapter", required=True, help="Path to LoRA adapter directory")
    parser.add_argument("--output", required=True, help="Directory to write merged weights")
    args = parser.parse_args()
    merge(args.base_model, args.adapter, args.output)


if __name__ == "__main__":
    main()
