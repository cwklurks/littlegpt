from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from datasets import Dataset

from .model import load_adapter, load_base_model
from .utils import format_prompt


@dataclass
class EvalResult:
    metrics: dict
    rows: List[dict]


def _simple_bleu(candidate: str, reference: str) -> float:
    cand_tokens = candidate.split()
    ref_tokens = reference.split()
    if not cand_tokens or not ref_tokens:
        return 0.0
    overlap = 0
    ref_counts = {}
    for token in ref_tokens:
        ref_counts[token] = ref_counts.get(token, 0) + 1
    cand_counts = {}
    for token in cand_tokens:
        cand_counts[token] = cand_counts.get(token, 0) + 1
    for token in cand_counts:
        overlap += min(cand_counts[token], ref_counts.get(token, 0))
    precision = overlap / len(cand_tokens)
    brevity_penalty = min(1.0, len(cand_tokens) / len(ref_tokens))
    return brevity_penalty * precision


def _batched_generate(model, tokenizer, prompts: List[str], max_new_tokens: int) -> List[str]:
    device = next(model.parameters()).device
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)
    outputs = model.generate(
        **encoded,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    responses: List[str] = []
    for prompt, text in zip(prompts, decoded):
        if text.startswith(prompt):
            responses.append(text[len(prompt) :].strip())
        else:
            responses.append(text.strip())
    return responses


def run_eval(
    model_id: str,
    dataset: Dataset,
    adapter_path: Optional[str] = None,
    batch_size: int = 4,
    max_new_tokens: int = 64,
    quantization: str = "auto",
    device_preference: str = "auto",
) -> EvalResult:
    if len(dataset) >= 20:
        split = dataset.train_test_split(test_size=0.1, seed=42)
        eval_ds = split["test"]
    else:
        eval_ds = dataset

    if adapter_path:
        tokenizer, model = load_adapter(
            adapter_path,
            model_id,
            device_preference=device_preference,
        )
    else:
        tokenizer, model = load_base_model(
            model_id,
            quantization=quantization,
            device_preference=device_preference,
        )

    rows = []
    em_scores = []
    bleu_scores = []
    for start in range(0, len(eval_ds), batch_size):
        batch = eval_ds[start : start + batch_size]
        prompts = [
            format_prompt(example["instruction"], example.get("input", ""))
            for example in batch
        ]
        gold = [example["output"] for example in batch]
        preds = _batched_generate(model, tokenizer, prompts, max_new_tokens=max_new_tokens)
        for prompt_text, target, pred in zip(prompts, gold, preds):
            exact = int(pred.strip() == target.strip())
            bleu = _simple_bleu(pred, target)
            em_scores.append(exact)
            bleu_scores.append(bleu)
            rows.append(
                {
                    "prompt": prompt_text,
                    "expected": target,
                    "prediction": pred,
                    "exact_match": bool(exact),
                    "bleu": round(bleu, 4),
                }
            )

    metrics = {
        "samples": len(rows),
        "exact_match": float(np.mean(em_scores)) if em_scores else 0.0,
        "bleu": float(np.mean(bleu_scores)) if bleu_scores else 0.0,
    }
    return EvalResult(metrics=metrics, rows=rows)
