"""Runtime environment diagnostics for local and hosted deployments."""

from __future__ import annotations

import importlib.util
import platform
from dataclasses import dataclass
from typing import List

import torch

from .utils import DeviceConfig, get_device_config


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # "ok", "warn", "error"
    detail: str


def _bitsandbytes_available() -> bool:
    return importlib.util.find_spec("bitsandbytes") is not None


def _faiss_available() -> bool:
    return importlib.util.find_spec("faiss") is not None or importlib.util.find_spec("faiss_cpu") is not None


def _dynamic_quant_available() -> bool:
    try:
        import torch.ao.quantization  # noqa: F401

        return True
    except Exception:  # pragma: no cover - environment specific
        return False


def _device_check(device: DeviceConfig) -> CheckResult:
    if device.name.startswith("cuda"):
        if torch.cuda.is_available():
            return CheckResult(
                name="CUDA device",
                status="ok",
                detail=f"Using {torch.cuda.get_device_name(torch.cuda.current_device())}",
            )
        return CheckResult(
            name="CUDA device",
            status="error",
            detail="CUDA selected but not available. Check GPU access or drivers.",
        )
    if device.name == "mps":
        if torch.backends.mps.is_available():
            return CheckResult(
                name="Apple MPS",
                status="ok",
                detail="Apple Silicon acceleration detected.",
            )
        return CheckResult(
            name="Apple MPS",
            status="warn",
            detail="MPS selected but PyTorch cannot access it. Falling back to CPU.",
        )
    return CheckResult(name="CPU execution", status="ok", detail="Using CPU fallback.")


def collect_environment_checks(device_preference: str, quantization_mode: str) -> List[CheckResult]:
    """Return a list of readiness checks for the current runtime."""

    device = get_device_config(device_preference)
    checks: List[CheckResult] = []

    checks.append(
        CheckResult(
            name="PyTorch version",
            status="ok",
            detail=f"torch {torch.__version__} on {platform.platform()}",
        )
    )

    checks.append(_device_check(device))

    if quantization_mode == "bnb-4bit":
        if not device.name.startswith("cuda"):
            checks.append(
                CheckResult(
                    name="bitsandbytes 4-bit",
                    status="error",
                    detail="Requires a CUDA GPU. Switch to auto or dynamic int8.",
                )
            )
        elif _bitsandbytes_available():
            checks.append(
                CheckResult(
                    name="bitsandbytes 4-bit",
                    status="ok",
                    detail="bitsandbytes detected – 4-bit quantization ready.",
                )
            )
        else:
            checks.append(
                CheckResult(
                    name="bitsandbytes 4-bit",
                    status="warn",
                    detail="Install bitsandbytes>=0.41 to enable 4-bit loading on CUDA.",
                )
            )
    elif quantization_mode == "dynamic-int8":
        dyn_available = _dynamic_quant_available()
        checks.append(
            CheckResult(
                name="Dynamic INT8 path",
                status="ok" if dyn_available else "warn",
                detail="Torch dynamic quantization available." if dyn_available else "Dynamic quantization modules not found – upgrade to PyTorch 1.13+.",
            )
        )

    if _faiss_available():
        checks.append(
            CheckResult(
                name="FAISS",
                status="ok",
                detail="FAISS found – high-recall embeddings ready.",
            )
        )
    else:
        checks.append(
            CheckResult(
                name="FAISS",
                status="warn",
                detail="Using fallback in-memory search. Install faiss-cpu for faster lookups.",
            )
        )

    return checks
