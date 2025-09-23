from __future__ import annotations

import streamlit as st

from lib.diagnostics import collect_environment_checks
from lib.model import DEFAULT_BASE_MODEL, load_base_model
from lib.utils import get_device_config, init_session_state, list_adapters

st.set_page_config(page_title="littlegpt", page_icon="🤖", layout="wide")
init_session_state(DEFAULT_BASE_MODEL)


def _inject_sidebar_styles() -> None:
    """Light UI polish: make built-in nav items bolder in the sidebar."""
    st.markdown(
        """
        <style>
        [data-testid="stSidebarNav"] a { font-weight: 700 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


_inject_sidebar_styles()


def _render_sidebar() -> None:
    # Emphasized quick navigation
    st.sidebar.header("Navigation")

    def _navigate(target: str) -> None:
        try:
            st.switch_page(target)
        except Exception:
            # Older Streamlit versions may not support switch_page; ignore.
            pass

    if st.sidebar.button("🏠 App", use_container_width=True):
        _navigate("app.py")
    if st.sidebar.button("💬 Chat", use_container_width=True):
        _navigate("pages/1_💬_Chat.py")
    if st.sidebar.button("🛠️ Fine-tune", use_container_width=True):
        _navigate("pages/2_🛠️_Fine_tune.py")

    try:
        st.sidebar.divider()
    except Exception:
        st.sidebar.markdown("---")

    st.sidebar.header("littlegpt settings")

    device_options = {
        "Auto (prefer GPU/MPS)": "auto",
        "Force CUDA": "cuda",
        "Force MPS": "mps",
        "Force CPU": "cpu",
    }
    current_device_pref = st.session_state.get("device_preference", "auto")
    default_device_idx = list(device_options.values()).index(current_device_pref)
    selected_device_label = st.sidebar.selectbox(
        "Device preference",
        list(device_options.keys()),
        index=default_device_idx,
    )
    st.session_state.device_preference = device_options[selected_device_label]

    quantization_labels = {
        "auto": "Auto (fp16/bf16)",
        "dynamic-int8": "Dynamic INT8 (CPU)",
        "bnb-4bit": "bitsandbytes 4-bit (GPU)",
    }
    current_quant = st.session_state.get("quantization_mode", "auto")
    quant_index = list(quantization_labels.keys()).index(current_quant)
    quant_selection = st.sidebar.selectbox(
        "Model precision",
        list(quantization_labels.keys()),
        index=quant_index,
        format_func=lambda key: quantization_labels[key],
    )
    st.session_state.quantization_mode = quant_selection

    device = get_device_config(st.session_state.device_preference)

    if quant_selection == "bnb-4bit":
        try:  # pragma: no cover - optional dependency
            import bitsandbytes  # noqa: F401
        except Exception:  # pragma: no cover - guidance message
            st.sidebar.warning("Install bitsandbytes to enable 4-bit loading on CUDA GPUs.")
        if not device.description.lower().startswith("gpu"):
            st.sidebar.warning("A CUDA GPU is required for bitsandbytes 4-bit quantization.")

    base_model_id = st.sidebar.text_input("Base model", st.session_state.base_model_id)
    st.session_state.base_model_id = base_model_id.strip() or DEFAULT_BASE_MODEL

    adapters = list_adapters()
    adapter_labels = ["<Base model>"] + [path.name for path in adapters]
    adapter_paths = [None] + [str(path) for path in adapters]

    current_adapter = st.session_state.active_adapter
    try:
        adapter_index = adapter_paths.index(current_adapter)
    except ValueError:
        adapter_index = 0
    selected_idx = st.sidebar.selectbox(
        "Active adapter",
        range(len(adapter_labels)),
        format_func=lambda idx: adapter_labels[idx],
        index=adapter_index,
    )
    st.session_state.active_adapter = adapter_paths[selected_idx]

    if quant_selection != "auto" and st.session_state.active_adapter:
        st.sidebar.warning("Quantization is ignored while a LoRA adapter is active.")

    with st.sidebar.expander("Generation controls", expanded=False):
        st.session_state.temperature = st.sidebar.slider(
            "Temperature", 0.0, 1.0, float(st.session_state.get("temperature", 0.0)), 0.05
        )
        st.session_state.top_p = st.sidebar.slider(
            "Top-p", 0.1, 1.0, float(st.session_state.get("top_p", 0.9)), 0.05
        )
        st.session_state.top_k = st.sidebar.slider(
            "Top-k (0 = off)", 0, 200, int(st.session_state.get("top_k", 0)), 1
        )
        st.session_state.max_new_tokens = st.sidebar.slider(
            "Max new tokens", 32, 256, int(st.session_state.get("max_new_tokens", 128)), 16
        )
        st.session_state.repetition_penalty = st.sidebar.slider(
            "Repetition penalty",
            1.0,
            2.0,
            float(st.session_state.get("repetition_penalty", 1.05)),
            0.05,
            help="Values above 1.0 push the model to avoid repeating the same phrase over and over."
        )
        st.session_state.no_repeat_ngram_size = st.sidebar.slider(
            "No-repeat n-gram (0 = off)",
            0,
            6,
            int(st.session_state.get("no_repeat_ngram_size", 3)),
            1,
            help="Prevents n-grams of this length from appearing multiple times in a single reply."
        )

    if st.sidebar.button("Pre-warm model cache"):
        try:
            load_base_model(
                st.session_state.base_model_id,
                quantization=st.session_state.quantization_mode,
                device_preference=st.session_state.device_preference,
            )
        except Exception as exc:  # pragma: no cover - surfaced to UI
            st.sidebar.error(f"Failed to load model: {exc}")
        else:
            st.sidebar.success("Model cached successfully.")

    st.sidebar.info(
        "Tip: set LITTLEGPT_MODEL_ID and pre-download with `huggingface-cli download $LITTLEGPT_MODEL_ID` to warm caches."
    )

    st.sidebar.markdown("---")
    device_description = device.description
    dtype_label = str(device.torch_dtype)
    if st.session_state.quantization_mode == "dynamic-int8":
        device_description = "CPU (dynamic int8)"
        dtype_label = "int8"
    st.sidebar.caption(f"Device: {device_description}\n\ndtype: {dtype_label}")


def _render_environment_checks() -> None:
    checks = collect_environment_checks(
        st.session_state.device_preference, st.session_state.quantization_mode
    )
    icons = {"ok": "✅", "warn": "⚠️", "error": "❌"}

    st.subheader("Environment readiness")
    for check in checks:
        icon = icons.get(check.status, "ℹ️")
        st.markdown(f"{icon} **{check.name}** — {check.detail}")

    if any(check.status == "error" for check in checks):
        st.error(
            "Resolve the errors above before deploying to a remote host or switching quantization modes."
        )
    elif any(check.status == "warn" for check in checks):
        st.info("Warnings highlight optional optimizations for smoother hosting.")
    st.caption(
        "Each item confirms hardware access, quantization support, or embedding search dependencies you’ll rely on when sharing the app off localhost."
    )


_render_sidebar()

st.title("🏠 littlegpt control center")
st.write(
    "This dashboard keeps the model and retrieval cache ready for remote deployments. "
    "Pick your defaults in the sidebar, then use the page links to chat or fine-tune."
)
st.markdown(
    "- **Chat**: Talk to the model, upload reference files, and monitor latency.\n"
    "- **Fine‑tune**: Adjust decoding defaults or launch a LoRA training run."
)
st.info(
    "Tip: Upload knowledge base files on the Chat page to enable lightweight RAG."
)

if st.session_state.base_model_id.strip() == "sshleifer/tiny-gpt2":
    st.warning(
        "`sshleifer/tiny-gpt2` is a minimal smoke-test model and tends to repeat itself. "
        "Set `LITTLEGPT_MODEL_ID` to a larger chat checkpoint for production use."
    )

_render_environment_checks()
