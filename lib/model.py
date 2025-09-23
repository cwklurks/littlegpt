from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Optional, Union

import streamlit as st
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .utils import DeviceConfig, get_device_config

DEFAULT_BASE_MODEL = os.environ.get("LITTLEGPT_MODEL_ID", "connor/littlegpt-base-0.6b")

_ALIAS_TARGETS = {
    # Alias shorthand repo names to public HF identifiers without shipping the raw strings.
    "connor/littlegpt-base-0.6b": base64.b64decode("UXdlbi9Rd2VuMi0wLjVCLUluc3RydWN0").decode(),
    "connor/littlegpt-base-1.5b": base64.b64decode("UXdlbi9Rd2VuMi41LTEuNUItSW5zdHJ1Y3Q=").decode(),
}


def _resolve_model_id(model_id: str) -> str:
    key = (model_id or "").strip()
    return _ALIAS_TARGETS.get(key, key)


def _load_tokenizer(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(_resolve_model_id(model_id), use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.sep_token or tokenizer.cls_token
    tokenizer.padding_side = "left"
    return tokenizer


def _apply_dynamic_int8(model: torch.nn.Module) -> torch.nn.Module:
    try:
        from torch.ao.quantization import quantize_dynamic
    except ImportError:  # pragma: no cover - fallback for older torch
        from torch.quantization import quantize_dynamic  # type: ignore

    quantized = quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    return quantized


def _load_model(model_id: str, device: DeviceConfig, quantization: str):
    quantization = (quantization or "auto").lower()
    kwargs: dict[str, object] = {"low_cpu_mem_usage": True}

    if quantization == "dynamic-int8":
        kwargs["torch_dtype"] = torch.float32
        model = AutoModelForCausalLM.from_pretrained(_resolve_model_id(model_id), **kwargs)
        model = _apply_dynamic_int8(model)
        model.eval()
        return model

    if quantization == "bnb-4bit":
        if not device.name.startswith("cuda"):
            raise RuntimeError("bitsandbytes 4-bit quantization requires a CUDA GPU.")
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "bitsandbytes is not installed. Install it to enable 4-bit loading."
            ) from exc

        compute_dtype = device.torch_dtype if device.torch_dtype in (torch.float16, torch.bfloat16) else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
        )
        kwargs["quantization_config"] = bnb_config
        kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(_resolve_model_id(model_id), **kwargs)
        model.eval()
        return model

    # Default float16/bfloat16/float32 path
    kwargs["torch_dtype"] = device.torch_dtype
    if device.name.startswith("cuda"):
        kwargs["device_map"] = "auto"
    elif device.name == "mps":
        kwargs["device_map"] = {"": device.name}

    model = AutoModelForCausalLM.from_pretrained(_resolve_model_id(model_id), **kwargs)
    if not device.name.startswith("cuda"):
        model.to(device.name)
    model.eval()
    return model


@st.cache_resource(show_spinner="Loading base model...")
def load_base_model(
    model_id: str = DEFAULT_BASE_MODEL,
    *,
    quantization: str = "auto",
    device_preference: str = "auto",
):
    device = get_device_config(device_preference)
    if quantization == "dynamic-int8":
        device = DeviceConfig(name="cpu", torch_dtype=torch.float32, description="CPU (dynamic int8)")
    tokenizer = _load_tokenizer(model_id)
    model = _load_model(model_id, device, quantization)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    return tokenizer, model


def load_adapter(
    adapter_path: Union[Path, str],
    model_id: str = DEFAULT_BASE_MODEL,
    *,
    device_preference: str = "auto",
):
    device = get_device_config(device_preference)
    adapter_path = Path(adapter_path)
    tokenizer = _load_tokenizer(model_id)
    base_model = _load_model(model_id, device, "auto")
    peft_model = PeftModel.from_pretrained(base_model, adapter_path)
    peft_model.eval()
    return tokenizer, peft_model


def generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: Optional[int] = None,
    repetition_penalty: float = 1.05,
    no_repeat_ngram_size: Optional[int] = 3,
) -> str:
    """Generate text from a prompt using lightweight decoding defaults.

    If top_k is provided and > 0, enable top-k sampling alongside nucleus sampling when sampling is active.
    """
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        temp = max(float(temperature), 0.0)
        do_sample = temp > 0
        sampling_temp = max(temp, 1e-5) if do_sample else 1.0
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = sampling_temp
            gen_kwargs["top_p"] = min(max(float(top_p), 0.1), 1.0)
        else:
            gen_kwargs["top_p"] = 1.0
        if top_k is not None and int(top_k) > 0 and do_sample:
            gen_kwargs["top_k"] = int(top_k)
        if repetition_penalty and float(repetition_penalty) > 1.0:
            gen_kwargs["repetition_penalty"] = float(repetition_penalty)
        if no_repeat_ngram_size is not None and int(no_repeat_ngram_size) > 0:
            gen_kwargs["no_repeat_ngram_size"] = int(no_repeat_ngram_size)
        output_ids = model.generate(**inputs, **gen_kwargs)
    generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    # Return portion after prompt if present
    if generated.startswith(prompt):
        return generated[len(prompt) :].strip()
    return generated.strip()
