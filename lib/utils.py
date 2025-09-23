import io
import shutil
import threading
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional

import streamlit as st
import torch

# Base directory helpers
ROOT_DIR = Path(__file__).resolve().parent.parent
ADAPTERS_DIR = ROOT_DIR / "adapters"


@dataclass(frozen=True)
class DeviceConfig:
    name: str
    torch_dtype: torch.dtype
    description: str


@st.cache_data(show_spinner=False)
def get_device_config(preferred: Optional[str] = None) -> DeviceConfig:
    """Return the preferred torch device and dtype depending on availability."""

    preferred = (preferred or "auto").lower()

    def _gpu_config() -> Optional[DeviceConfig]:
        if not torch.cuda.is_available():
            return None
        device_index = torch.cuda.current_device()
        name = f"cuda:{device_index}"
        cap_major, cap_minor = torch.cuda.get_device_capability(device_index)
        desc = torch.cuda.get_device_name(device_index)
        # Prefer bfloat16 when supported, else float16
        supports_bf16 = torch.cuda.get_device_properties(device_index).major >= 8
        dtype = torch.bfloat16 if supports_bf16 else torch.float16
        description = f"GPU ({desc}, capability {cap_major}.{cap_minor})"
        return DeviceConfig(name=name, torch_dtype=dtype, description=description)

    def _mps_config() -> Optional[DeviceConfig]:
        if not torch.backends.mps.is_available():
            return None
        description = "Apple Silicon (MPS)"
        return DeviceConfig(name="mps", torch_dtype=torch.float16, description=description)

    if preferred == "cuda":
        gpu = _gpu_config()
        if gpu:
            return gpu
    elif preferred == "mps":
        mps = _mps_config()
        if mps:
            return mps
    elif preferred == "cpu":
        return DeviceConfig(name="cpu", torch_dtype=torch.float32, description="CPU")

    # Auto mode: prefer CUDA, then MPS, then CPU
    gpu = _gpu_config()
    if gpu:
        return gpu
    mps = _mps_config()
    if mps:
        return mps

    return DeviceConfig(name="cpu", torch_dtype=torch.float32, description="CPU")


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_adapters() -> List[Path]:
    ensure_directory(ADAPTERS_DIR)
    return sorted([p for p in ADAPTERS_DIR.iterdir() if p.is_dir()])


def delete_adapter(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def zip_adapter(src_dir: Path, dest_zip: Path) -> Path:
    ensure_directory(dest_zip.parent)
    with zipfile.ZipFile(dest_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in src_dir.rglob("*"):
            if item.is_file():
                zf.write(item, item.relative_to(src_dir))
    return dest_zip


def unzip_adapter(zip_bytes: bytes, dest_dir: Path) -> Path:
    ensure_directory(dest_dir)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        zf.extractall(dest_dir)
    return dest_dir


def append_log(message: str) -> None:
    timestamp = datetime.utcnow().strftime("%H:%M:%S")
    st.session_state.setdefault("logs", [])
    st.session_state.logs.append(f"[{timestamp}] {message}")


log_lock = threading.Lock()


def thread_safe_log(message: str) -> None:
    with log_lock:
        append_log(message)


def chunk_text(text: str, max_tokens: int = 320, overlap: int = 48) -> List[str]:
    """Split text into overlapping chunks sized ~max_tokens tokens (word-level)."""
    words = text.split()
    if not words:
        return []

    if max_tokens <= 0:
        return [text]

    stride = max(max_tokens - overlap, 1)
    chunks: List[str] = []
    for start in range(0, len(words), stride):
        chunk = " ".join(words[start : start + max_tokens])
        if chunk:
            chunks.append(chunk)
    return chunks


def format_prompt(instruction: str, input_text: str = "", include_response: bool = False, response: str = "") -> str:
    instruction = instruction.strip()
    input_text = input_text.strip()
    response_block = ""
    if include_response:
        response_block = f"\n\n### Response:\n{response.strip()}"
    return (
        f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:" + response_block
    )


def init_session_state(default_base_model: str) -> None:
    """Ensure required Streamlit session keys exist."""
    defaults: dict[str, Any] = {
        "base_model_id": default_base_model,
        "active_adapter": None,
        "temperature": 0.0,
        "top_p": 0.9,
        "max_new_tokens": 128,
        "repetition_penalty": 1.05,
        "no_repeat_ngram_size": 3,
        "logs": list,
        "is_training": False,
        "train_progress": "Idle",
        "last_dataset_bytes": None,
        "last_adapter_path": None,
        "rag_store_cache": dict,
        "rag_top_k": 3,
        "rag_chunk_size": 320,
        "device_preference": "auto",
        "quantization_mode": "auto",
        "chat_history": list,
        "last_generation_stats": dict,
        "latency_metrics": lambda: {
            "count": 0,
            "total_latency": 0.0,
            "total_tokens": 0,
        },
        "tiny_model_warned": False,
        "last_eval_rows": list,
        "sent_intro": False,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            if callable(value):
                st.session_state[key] = value()
            else:
                st.session_state[key] = value
