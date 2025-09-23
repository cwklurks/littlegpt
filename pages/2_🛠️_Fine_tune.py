from __future__ import annotations

import threading
import time

import streamlit as st

from lib.model import DEFAULT_BASE_MODEL
from lib.training import TrainingSummary, build_dataset, sft_train_lora
from lib.utils import init_session_state, thread_safe_log

init_session_state(DEFAULT_BASE_MODEL)

def _inject_sidebar_styles() -> None:
    st.markdown(
        """
        <style>
        [data-testid=\"stSidebarNav\"] a { font-weight: 700 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

_inject_sidebar_styles()

st.title("🛠️ Fine‑tune")

st.caption("Customize responses with generation controls or run LoRA fine‑tuning.")

st.session_state.setdefault("training_error", None)


def _start_training(
    base_model_id: str,
    file_bytes: bytes,
    adapter_name: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    learning_rate: float,
    num_epochs: float,
    batch_size: int,
    max_seq_length: int,
) -> None:
    def worker():
        try:
            dataset = build_dataset(file_bytes)
            st.session_state.last_dataset_bytes = file_bytes
            thread_safe_log(f"Loaded dataset with {len(dataset)} rows.")
            summary: TrainingSummary = sft_train_lora(
                model_id=base_model_id,
                dataset=dataset,
                adapter_name=adapter_name,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                learning_rate=learning_rate,
                num_train_epochs=num_epochs,
                batch_size=batch_size,
                max_seq_length=max_seq_length,
            )
            st.session_state.last_adapter_path = str(summary.adapter_path)
            completion_msg = f"Training finished. Adapter saved to {summary.adapter_path}."
            if summary.loss is not None:
                completion_msg += f" Final loss: {summary.loss:.4f}."
            thread_safe_log(completion_msg)
            st.session_state.train_progress = "Complete"
        except Exception as exc:  # pragma: no cover - surfaced to UI
            st.session_state.training_error = str(exc)
            thread_safe_log(f"Training failed: {exc}")
            st.session_state.train_progress = "Failed"
        finally:
            st.session_state.is_training = False

    st.session_state.is_training = True
    st.session_state.train_progress = "Running"
    st.session_state.training_error = None
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()


tab_quick, tab_advanced = st.tabs(["Quick tune", "Advanced (LoRA training)"])

with tab_quick:
    st.subheader("Quick defaults")
    st.markdown(
        "Adjust these defaults to make the Chat page respond faster or with more variety. "
        "They update immediately for any new conversation."
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        st.session_state.temperature = st.slider("Temperature", 0.0, 1.0, float(st.session_state.get("temperature", 0.0)), 0.05)
        st.session_state.max_new_tokens = st.slider("Max new tokens", 32, 256, int(st.session_state.get("max_new_tokens", 128)), 16)
    with col2:
        st.session_state.top_p = st.slider("Top-p", 0.1, 1.0, float(st.session_state.get("top_p", 0.9)), 0.05)
        st.session_state.top_k = st.slider("Top-k (0 = off)", 0, 200, int(st.session_state.get("top_k", 0)), 1)
    with col3:
        st.session_state.rag_top_k = st.slider(
            "RAG chunks",
            1,
            8,
            int(st.session_state.get("rag_top_k", 3)),
            1,
            help="How many retrieved context chunks to pass from the knowledge base when chatting.",
        )
        st.session_state.use_rag = st.checkbox(
            "Use RAG",
            value=bool(st.session_state.get("use_rag", True)),
            help="Uncheck to disable retrieval-augmented generation even if documents are uploaded.",
        )

    st.session_state.repetition_penalty = st.slider(
        "Repetition penalty",
        1.0,
        2.0,
        float(st.session_state.get("repetition_penalty", 1.05)),
        0.05,
        help="Higher values (e.g. 1.1) strongly discourage repeated words in long answers.",
    )
    st.session_state.no_repeat_ngram_size = st.slider(
        "No-repeat n-gram (0 = off)",
        0,
        6,
        int(st.session_state.get("no_repeat_ngram_size", 3)),
        1,
        help="Ensures the model does not reuse any n-gram of this length within one response.",
    )

    st.caption("These defaults apply immediately on the Chat page.")

with tab_advanced:
    st.markdown("Train a lightweight LoRA adapter and export it for deployment.")

    with st.expander("How LoRA fine-tuning works", expanded=False):
        st.markdown(
            "- **LoRA adapters** add a small number of trainable parameters on top of the base model.\n"
            "- Training runs on the device you selected in the sidebar—prefer CUDA for best speed.\n"
            "- When training finishes, the adapter is saved under `./adapters` so it can be re-used or uploaded to Hugging Face."
        )

    with st.form("lora_form"):
        uploaded = st.file_uploader(
            "Training data (.jsonl)",
            type=["jsonl"],
            key="train_uploader",
            help="Each line should contain instruction/input/output fields.",
        )
        adapter_name = st.text_input(
            "Adapter name",
            value=f"adapter_{int(time.time())}",
            help="Used for the output folder name under ./adapters.",
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            lora_r = st.number_input("LoRA rank (r)", min_value=1, max_value=128, value=16, step=1)
            learning_rate = st.number_input(
                "Learning rate", min_value=1e-6, max_value=1e-2, value=2e-4, format="%e"
            )
        with col2:
            lora_alpha = st.number_input("LoRA alpha", min_value=1, max_value=512, value=32, step=1)
            num_epochs = st.number_input("Epochs", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
        with col3:
            lora_dropout = st.number_input("LoRA dropout", min_value=0.0, max_value=0.5, value=0.05, step=0.01)
            batch_size = st.number_input("Batch size", min_value=1, max_value=64, value=4, step=1)

        max_seq_length = st.number_input(
            "Max sequence length", min_value=128, max_value=2048, value=1024, step=128
        )

        submitted = st.form_submit_button("Start training", use_container_width=True)

    if submitted:
        if st.session_state.is_training:
            st.warning("Training already in progress.")
        elif uploaded is None:
            st.error("Please upload a JSONL dataset before starting.")
        elif not adapter_name.strip():
            st.error("Adapter name is required.")
        else:
            base_model_id = st.session_state.get("base_model_id", DEFAULT_BASE_MODEL)
            _start_training(
                base_model_id=base_model_id,
                file_bytes=uploaded.getvalue(),
                adapter_name=adapter_name.strip(),
                lora_r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=float(lora_dropout),
                learning_rate=float(learning_rate),
                num_epochs=float(num_epochs),
                batch_size=int(batch_size),
                max_seq_length=int(max_seq_length),
            )
            st.success(
                f"Training started for adapter `{adapter_name}`. Monitor the live logs below and leave this tab open."
            )

    status_col, info_col = st.columns([1, 2])
    with status_col:
        st.metric("Training status", st.session_state.train_progress)
        st.metric("Active adapter", st.session_state.get("last_adapter_path", "-"))

    with info_col:
        if st.session_state.training_error:
            st.error(st.session_state.training_error)
        else:
            st.info(
                "Adapters are stored in the `./adapters` directory. Activate one via the sidebar's Active adapter selector."
            )

    st.subheader("Live logs")
    logs = st.session_state.get("logs", [])
    if logs:
        log_text = "\n".join(logs[-200:])
        st.code(log_text, language="text")
        st.download_button(
            "Download logs",
            log_text,
            file_name="littlegpt_lora_training.log",
            mime="text/plain",
        )
    else:
        st.caption("Logs will appear here once training starts.")
