from __future__ import annotations

import hashlib
import re
import time
from typing import List

import streamlit as st
from pathlib import Path

from lib.model import DEFAULT_BASE_MODEL, generate, load_adapter, load_base_model
from lib.rag import RAGConfig, get_rag_store
from lib.utils import init_session_state

init_session_state(DEFAULT_BASE_MODEL)

if st.session_state.get("base_model_id") == "connor/littlegpt-base-1.5b":
    st.session_state.base_model_id = DEFAULT_BASE_MODEL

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

st.title("💬 Chat")

# Header actions and status
header_left, header_right = st.columns([3, 1])
with header_left:
    st.caption("Chat with the base model or an adapter.")
with header_right:
    if st.button("🧹 Clear chat", key="clear_chat_top", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.pop("last_generation_stats", None)
        st.session_state.pop("latency_metrics", None)
        st.session_state.sent_intro = False

active_adapter_path = st.session_state.get("active_adapter")
base_model_id_for_status = st.session_state.get("base_model_id") or DEFAULT_BASE_MODEL
active_label = (
    f"Adapter: {Path(active_adapter_path).name}" if active_adapter_path else f"Base model: {base_model_id_for_status}"
)
st.caption(f"Active — {active_label}")

INTRO_LINE = "I'm Littlegpt, Connor's concise assistant. How can I help?"
NO_FILES_LINE = "No files were found to reference, so I'm answering from general knowledge."
IDENTITY_PATTERNS = [
    re.compile(r"^(iam|im|helloim|hiim|heyim|its|thisis|callme|youcancallme|mynameis)litt"),
    re.compile(r"^litt(le|le)?g?pt?(is|aim|ai|was|here|can|exists|helps|provides|offers|supports|assists)?"),
    re.compile(r"^aslitt"),
]
IDENTITY_QUERY_PHRASES = (
    "who are you",
    "who are u",
    "what are you",
    "what is littlegpt",
    "introduce yourself",
    "tell me about yourself",
    "your name",
)


def _looks_like_identity(line: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "", line.lower())
    if not normalized or "litt" not in normalized:
        return False
    if any(pattern.match(normalized) for pattern in IDENTITY_PATTERNS):
        return True
    return any(keyword in normalized for keyword in ("assistant", "createdbyconnor", "connorsteam", "createdby"))


def _should_allow_identity(prompt_text: str) -> bool:
    lowered = prompt_text.lower()
    return any(phrase in lowered for phrase in IDENTITY_QUERY_PHRASES)


def _wants_verbatim(prompt_text: str) -> bool:
    lowered = prompt_text.lower()
    direct_triggers = (
        "verbatim",
        "word for word",
        "exact words",
        "quote the",
        "quote from",
        "exactly does",
    )
    if any(trigger in lowered for trigger in direct_triggers):
        return True
    file_hints = (".txt", "document", "file", "doc", "uploaded text")
    if "what does" in lowered and " say" in lowered and any(hint in lowered for hint in file_hints):
        return True
    if lowered.startswith("show the") and any(hint in lowered for hint in file_hints):
        return True
    return False


def _format_verbatim_response(
    store, context_chunks: List[tuple[str, str, float]], max_sources: int = 2
) -> tuple[str, List[str]]:
    excerpts: List[str] = []
    included_sources: List[str] = []
    seen_sources: set[str] = set()
    for source, _text, _score in context_chunks:
        if source in seen_sources:
            continue
        seen_sources.add(source)
        chunks = store.get_document_chunks(source)
        if not chunks:
            continue
        deduped_chunks: List[str] = []
        for chunk in chunks:
            stripped = chunk.strip()
            if not stripped:
                continue
            if deduped_chunks and stripped == deduped_chunks[-1]:
                continue
            deduped_chunks.append(stripped)
        combined = "\n\n".join(deduped_chunks).strip()
        if not combined:
            continue
        formatted = "\n".join(line.rstrip() for line in combined.splitlines())
        excerpt = f"From `{source}`:\n```text\n{formatted}\n```"
        excerpts.append(excerpt)
        included_sources.append(source)
        if len(excerpts) >= max_sources:
            break
    if not excerpts:
        return "No matching text found in the uploaded documents.", []
    return "\n\n".join(excerpts), included_sources


def _clean_model_output(text: str) -> str:
    if not text:
        return ""
    cleaned_lines: List[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        lowered = stripped.lower()
        if lowered.startswith("###"):
            continue
        if lowered.startswith("user instruction:"):
            continue
        if lowered.startswith("context:"):
            continue
        if lowered.startswith("user inquiry:"):
            continue
        cleaned_lines.append(stripped)
    cleaned = "\n".join(cleaned_lines).strip()
    if cleaned:
        return cleaned
    return text.strip()


FOLLOWUP_PHRASES = (
    "is there anything else",
    "let me know",
    "anything else you need",
    "what can i assist",
    "what can i help",
    "feel free to ask",
    "happy to help",
    "here to help",
    "anything further",
)


def _strip_followups(text: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    filtered = [s for s in sentences if not any(phrase in s.lower() for phrase in FOLLOWUP_PHRASES)]
    return " ".join(filtered).strip()


def _limit_sentences(text: str, max_sentences: int = 4) -> str:
    if max_sentences <= 0:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text)
    limited = sentences[:max_sentences]
    return " ".join(limited).strip()


def _remove_emojis(text: str) -> str:
    return re.sub(r"[\U0001F300-\U0001FAFF\U00002700-\U000027BF]", "", text)

st.caption("Chat with the base model or an adapter.")
st.markdown(
    "1. **Set your device & precision in the sidebar** so tensors load where you expect.\n"
    "2. **Optionally upload documents** below to ground answers with retrieval.\n"
    "3. **Ask a question** in the chat box and monitor latency metrics on the right."
)

st.session_state.setdefault("rag_store_cache", {})
quantization_mode = st.session_state.get("quantization_mode", "auto")
device_preference = st.session_state.get("device_preference", "auto")

if st.session_state.get("active_adapter") and quantization_mode != "auto":
    st.sidebar.warning(
        "Quantization is ignored while an adapter is active; loading base model weights in full precision."
    )

rag_chunk_size_default = int(st.session_state.get("rag_chunk_size", 320))
rag_top_k_default = int(st.session_state.get("rag_top_k", 3))
rag_store = None

with st.expander("Knowledge base (RAG)", expanded=False):
    st.markdown("Upload plain-text, Markdown, or JSON files to build an embedding index.")
    rag_chunk_size = st.slider(
        "Chunk size (tokens)",
        min_value=160,
        max_value=512,
        value=rag_chunk_size_default,
        step=16,
        help="Approximate size of each chunk measured in tokens. Smaller values give more granular context; larger values keep more surrounding sentences together.",
    )
    st.session_state.rag_chunk_size = rag_chunk_size

    rag_top_k = st.slider(
        "Max context chunks",
        min_value=1,
        max_value=8,
        value=rag_top_k_default,
        step=1,
        help="How many of the highest scoring chunks (snippets of your uploaded docs) are appended to each prompt. More chunks = broader context but longer prompts.",
    )
    st.session_state.rag_top_k = rag_top_k

    rag_config = RAGConfig(chunk_size=int(rag_chunk_size), overlap=48)
    rag_store = get_rag_store(rag_config)

    uploaded_files = st.file_uploader(
        "Add reference files (txt, md, json)",
        type=["txt", "md", "jsonl", "json"],
        accept_multiple_files=True,
        key="rag_uploader",
    )
    if uploaded_files:
        added_chunks = 0
        added_docs = 0
        for file in uploaded_files:
            data = file.getvalue()
            digest = hashlib.md5(data).hexdigest()
            doc_key = f"{file.name}-{digest}"
            if doc_key in st.session_state.rag_store_cache:
                continue
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                text = data.decode("utf-8", errors="ignore")
            chunks_added, _ = rag_store.add_document(doc_key, file.name, text)
            if not chunks_added:
                continue
            st.session_state.rag_store_cache[doc_key] = {
                "name": file.name,
                "chunks": chunks_added,
            }
            added_chunks += chunks_added
            added_docs += 1
        if added_docs:
            st.success(f"Loaded {added_docs} document(s) into the knowledge base ({added_chunks} chunks).")
        elif uploaded_files:
            st.info("No new content detected (duplicates or empty files).")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.write(
            f"Stored documents: {len(st.session_state.rag_store_cache)} "
            f"({rag_store.chunk_count} chunks)"
        )
    with col2:
        if st.button("Clear knowledge base"):
            rag_store.clear()
            st.session_state.rag_store_cache = {}
            st.success("Cleared uploaded context.")

    if st.session_state.rag_store_cache:
        with st.expander("Preview stored chunks", expanded=False):
            for meta in st.session_state.rag_store_cache.values():
                st.markdown(f"**{meta['name']}** – {meta['chunks']} chunks")

if rag_store is None:
    rag_store = get_rag_store(
        RAGConfig(chunk_size=int(st.session_state.get("rag_chunk_size", 320)), overlap=48)
    )


# (Clear chat handled by header button above)

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask littlegpt anything…")

if prompt:
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    base_model_id = st.session_state.get("base_model_id")
    active_adapter = st.session_state.get("active_adapter")

    try:
        if active_adapter:
            tokenizer, model = load_adapter(
                active_adapter,
                base_model_id,
                device_preference=device_preference,
            )
        else:
            tokenizer, model = load_base_model(
                base_model_id,
                quantization=quantization_mode,
                device_preference=device_preference,
            )
    except Exception as exc:  # pragma: no cover - surfacing to UI
        with st.chat_message("assistant"):
            st.error(f"Failed to load model: {exc}")
        st.stop()

    context_chunks: List[tuple[str, str, float]] = []
    if rag_store.chunk_count:
        context_chunks = rag_store.search(prompt, top_k=rag_top_k)

    conversation_prefix = "\n".join(
        f"{msg['role'].capitalize()}: {msg['content']}"
        for msg in st.session_state.chat_history[-6:-1]
        if msg["role"] != "system"
    )

    context_sections: List[str] = []
    if conversation_prefix:
        context_sections.append("Conversation so far:\n" + conversation_prefix)
    if context_chunks:
        joined = "\n\n".join(f"[{src}] {text}" for src, text, _ in context_chunks)
        context_sections.append("Context documents:\n" + joined)

    input_block = "\n\n".join(context_sections) if context_sections else "No additional context available."
    want_verbatim = _wants_verbatim(prompt)
    response = ""
    latency = 0.0
    new_tokens = 0

    if want_verbatim and context_chunks:
        start_time = time.time()
        response, sources_used = _format_verbatim_response(rag_store, context_chunks)
        latency = time.time() - start_time
        with st.chat_message("assistant"):
            st.markdown(response)
            st.caption(
                f"Provided verbatim excerpts from {len(sources_used)} document(s). "
                f"Context chunks used: {len(context_chunks)}."
            )
        new_tokens = len(tokenizer.encode(response))
    else:
        allow_identity = _should_allow_identity(prompt)
        need_context_note = not context_chunks and not allow_identity
        max_sentences = 3 if need_context_note else 4

        prompt_template = (
            "You are Littlegpt, Connor's concise assistant. State your identity once at the start of a conversation and only repeat it if the user explicitly asks. Respond in at most four short sentences, without small talk, follow-up questions, or offers of extra help unless requested. Do not use emojis. Use the provided context when it helps.\n\n"
            "### User Instruction:\n{instruction}\n\n### Context:\n{context}\n\n### Answer:".format(
                instruction=prompt.strip(),
                context=input_block.strip(),
            )
        )

        start_time = time.time()
        with st.chat_message("assistant"):
            with st.spinner("Generating response..."):
                raw_response = generate(
                    model,
                    tokenizer,
                    prompt_template,
                    max_new_tokens=int(st.session_state.get("max_new_tokens", 128)),
                    temperature=float(st.session_state.get("temperature", 0.7)),
                    top_p=float(st.session_state.get("top_p", 0.9)),
                    top_k=int(st.session_state.get("top_k", 0)) or None,
                    repetition_penalty=float(st.session_state.get("repetition_penalty", 1.05)),
                    no_repeat_ngram_size=int(st.session_state.get("no_repeat_ngram_size", 3)) or None,
                )
            latency = time.time() - start_time
            intro_sent = bool(st.session_state.get("sent_intro", False))
            response = _clean_model_output(raw_response)
            response = _strip_followups(response)
            response = _limit_sentences(response, max_sentences)
            response = _remove_emojis(response)
            lines = [line.strip() for line in response.splitlines() if line.strip()]
            if allow_identity:
                filtered_lines = lines.copy()
            else:
                filtered_lines = [line for line in lines if not _looks_like_identity(line)]
            should_add_intro = not intro_sent
            if not filtered_lines and not should_add_intro:
                filtered_lines = lines.copy()
            if should_add_intro:
                if not filtered_lines or filtered_lines[0] != INTRO_LINE:
                    filtered_lines.insert(0, INTRO_LINE)
                st.session_state.sent_intro = True
            deduped: List[str] = []
            for line in filtered_lines:
                if deduped and line.lower() == deduped[-1].lower():
                    continue
                deduped.append(line)
            if need_context_note:
                note_present = any("no file" in line.lower() or "no files" in line.lower() for line in deduped)
                if not note_present:
                    deduped.append(NO_FILES_LINE)
            response = "\n\n".join(deduped).strip()
            base_model_id = (st.session_state.get("base_model_id") or "").strip()
            if base_model_id == "sshleifer/tiny-gpt2":
                words = [w.strip(",.!?;:").lower() for w in response.split() if w]
                if len(words) >= 20 and len(set(words)) <= 5:
                    response = (
                        "Heads up: the placeholder model `sshleifer/tiny-gpt2` is loaded, so replies may be "
                        "gibberish. Set `LITTLEGPT_MODEL_ID` to a larger chat model (e.g. `microsoft/phi-2`, `Nous-Hermes-2-Mistral-7B`) and restart the app."
                    )
                    if not st.session_state.get("tiny_model_warned"):
                        st.sidebar.warning(
                            "`sshleifer/tiny-gpt2` is only for smoke tests and tends to repeat itself. Configure LITTLEGPT_MODEL_ID for real use."
                        )
                        st.session_state.tiny_model_warned = True
            st.markdown(response)
            st.caption(
                f"Generated {len(tokenizer.encode(response))} tokens in {latency:.2f}s. "
                f"Context chunks used: {len(context_chunks)}."
            )
        new_tokens = len(tokenizer.encode(response))

    new_tokens = max(new_tokens, 1)
    metrics_defaults = {"count": 0, "total_latency": 0.0, "total_tokens": 0}
    metrics = st.session_state.setdefault("latency_metrics", metrics_defaults.copy())
    for key, default_value in metrics_defaults.items():
        if key not in metrics:
            metrics[key] = default_value
    metrics["count"] += 1
    metrics["total_latency"] += latency
    metrics["total_tokens"] += new_tokens
    st.session_state.latency_metrics = metrics

    st.session_state.chat_history.append({"role": "assistant", "content": response})
    st.session_state["last_generation_stats"] = {
        "latency": latency,
        "tokens": new_tokens,
        "chunks": len(context_chunks),
    }

stats = st.session_state.get("last_generation_stats")
if stats:
    st.sidebar.caption(
        f"Last response: {stats['tokens']} tokens in {stats['latency']:.2f}s "
        f"using {stats['chunks']} context chunk(s)."
    )

metrics = st.session_state.get("latency_metrics")
if metrics:
    metrics_defaults = {"count": 0, "total_latency": 0.0, "total_tokens": 0}
    for key, default_value in metrics_defaults.items():
        metrics.setdefault(key, default_value)
    st.session_state.latency_metrics = metrics
if metrics and metrics.get("count"):
    avg_latency = metrics["total_latency"] / metrics["count"]
    tokens_per_second = metrics["total_tokens"] / max(metrics["total_latency"], 1e-6)
    st.sidebar.metric("Avg latency", f"{avg_latency:.2f}s")
    st.sidebar.metric("Avg tokens/sec", f"{tokens_per_second:.1f}")
    st.sidebar.caption(
        "Context chunks are the top-matching snippets taken from your knowledge base and appended to each prompt."
    )
