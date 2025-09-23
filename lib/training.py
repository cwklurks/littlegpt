from __future__ import annotations

import io
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer

from .utils import ADAPTERS_DIR, format_prompt, get_device_config, ensure_directory, thread_safe_log


@dataclass
class TrainingSummary:
    adapter_path: Path
    train_samples: int
    epochs: float
    loss: Optional[float]


def _ensure_tokenizer(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.sep_token
    tokenizer.padding_side = "right"
    return tokenizer


def build_dataset(jsonl_bytes: bytes) -> Dataset:
    buffer = io.StringIO(jsonl_bytes.decode("utf-8"))
    records = []
    for idx, raw_line in enumerate(buffer, start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {idx}: {exc}") from exc
        instruction = str(payload.get("instruction", "")).strip()
        input_text = str(payload.get("input", "")).strip()
        output_text = str(payload.get("output", "")).strip()
        if not instruction or not output_text:
            raise ValueError(f"Line {idx} must include 'instruction' and 'output'")
        prompt = format_prompt(instruction, input_text)
        text = format_prompt(instruction, input_text, include_response=True, response=output_text)
        records.append(
            {
                "instruction": instruction,
                "input": input_text,
                "output": output_text,
                "prompt": prompt,
                "text": text,
            }
        )
    if not records:
        raise ValueError("Uploaded file contained no valid rows.")
    return Dataset.from_list(records)


def _load_train_model(model_id: str):
    device = get_device_config()
    kwargs = {"torch_dtype": device.torch_dtype}
    if device.name.startswith("cuda"):
        kwargs["device_map"] = "auto"
    elif device.name == "mps":
        kwargs["device_map"] = {"": device.name}
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if not device.name.startswith("cuda"):
        model.to(device.name)
    model.config.use_cache = False
    return model


def sft_train_lora(
    model_id: str,
    dataset: Dataset,
    adapter_name: str,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    learning_rate: float = 2e-4,
    num_train_epochs: float = 1.0,
    batch_size: int = 4,
    max_seq_length: int = 1024,
) -> TrainingSummary:
    ensure_directory(ADAPTERS_DIR)
    adapter_dir = ADAPTERS_DIR / adapter_name
    if adapter_dir.exists():
        raise ValueError(f"Adapter '{adapter_name}' already exists. Choose a different name.")

    tokenizer = _ensure_tokenizer(model_id)
    model = _load_train_model(model_id)

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "down_proj",
            "up_proj",
        ],
    )

    dataset = dataset.shuffle(seed=42)

    with tempfile.TemporaryDirectory() as tmp_dir:
        training_args = TrainingArguments(
            output_dir=tmp_dir,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=1,
            warmup_ratio=0.03,
            learning_rate=learning_rate,
            fp16=model.dtype == torch.float16,
            bf16=model.dtype == torch.bfloat16,
            logging_steps=max(1, len(dataset) // max(batch_size, 1)),
            save_strategy="no",
            report_to=[],
        )

        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset,
            args=training_args,
            peft_config=lora_config,
            tokenizer=tokenizer,
            dataset_text_field="text",
            max_seq_length=max_seq_length,
            packing=False,
        )

        thread_safe_log("Starting LoRA training ...")
        trainer.train()
        metrics = trainer.state.log_history[-1] if trainer.state.log_history else {}
        thread_safe_log("Training complete. Saving adapter ...")
        ensure_directory(adapter_dir)
        trainer.model.save_pretrained(adapter_dir)

    loss = metrics.get("loss") if isinstance(metrics, dict) else None
    return TrainingSummary(
        adapter_path=adapter_dir,
        train_samples=len(dataset),
        epochs=num_train_epochs,
        loss=loss,
    )


def save_adapter(adapter_dir: Path) -> Path:
    ensure_directory(adapter_dir)
    return adapter_dir
