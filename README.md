# littlegpt

littlegpt is a private, local-first model and Streamlit workspace created by Connor. It’s optimized for Retrieval-Augmented Generation (RAG) and regular conversation, with tools to fine-tune LoRA adapters, manage them, and run quick evaluations on your own data.

## Features

- Chat UI with optional retrieval-augmented context built from uploaded `.txt`/`.md`/`.jsonl` files using sentence-transformer embeddings + FAISS search.
- One-click loading of the default `connor/littlegpt-base-0.6b` base model (override via `LITTLEGPT_MODEL_ID`) or any locally saved LoRA adapter.
- Background LoRA fine-tuning on instruction datasets with live log updates.
- Adapter management (activate, delete, export/import) and quick evaluation with exact match + BLEU.
- Utility script to merge adapters back into full model weights.
- Performance-aware model loading with device overrides, dynamic INT8 quantization for CPU, and optional bitsandbytes 4-bit loading on CUDA GPUs.
- Environment readiness checklist that highlights missing CUDA/bitsandbytes/FAISS pieces before you deploy.

## Requirements

- Python 3.10+
- CPU-only runtime works; GPU (CUDA or MPS) is auto-detected and can be forced from the sidebar.
- Install `bitsandbytes` if you plan to use 4-bit CUDA loading (optional).

## Quickstart

```bash
make dev
make run
```

or follow the manual steps:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# (Optional) Set your base model id or local path
# export LITTLEGPT_MODEL_ID="<hf-repo-or-local-path>"  # defaults to connor/littlegpt-base-0.6b
# (Optional) Pre-download weights to avoid first-run latency:
# huggingface-cli download "${LITTLEGPT_MODEL_ID:-connor/littlegpt-base-0.6b}"
streamlit run app.py
```

To expose the app off localhost (e.g. Docker, cloud VM, or Spaces), run:

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 7860
```

Then forward or proxy the chosen port. The built-in environment checklist helps confirm GPU/quantization dependencies are available before you share the URL.

## Dataset Format

Training and evaluation expect newline-delimited JSON (`.jsonl`) with three fields:

```jsonl
{"instruction": "Echo last word only", "input": "alpha beta gamma", "output": "gamma"}
{"instruction": "Translate to French", "input": "Good morning", "output": "Bonjour"}
```

During fine-tuning a simple template is built automatically:

```
### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}
```

## Fine-tuning Workflow

1. Open **🛠️ Fine-tune**.
2. Upload your JSONL dataset (20+ rows recommended).
3. Configure LoRA hyperparameters (rank, alpha, dropout, learning rate, epochs, batch size).
4. Start training — progress appears in the live log while the UI stays responsive.
5. Completed adapters are saved to `./adapters/<adapter_name>` and become available from the sidebar and **📦 Adapters** page.

## Evaluation

Use the **📈 Evaluate** page to:

- Reuse the latest training dataset or upload a new JSONL file.
- Run deterministic generations (temperature 0) on a small holdout (10% if ≥20 rows).
- Review aggregate metrics plus per-example predictions.

## Retrieval Augmented Generation

On the **💬 Chat** page you can upload text/markdown/JSON(L) files. Content is split into ~200–400 token chunks (adjustable) and embedded with `sentence-transformers/all-MiniLM-L6-v2`. The vectors are cached per-file (hash keyed) and searched with FAISS for each query; the top-k matches (also configurable) are injected into the prompt before generation. Clear or pre-warm the store from the RAG expander at any time.

## Performance Tips

- Use the sidebar to select a device preference and quantization strategy. Dynamic INT8 runs completely on CPU; bitsandbytes 4-bit requires CUDA + the extra dependency.
- Click **Pre-warm model cache** to load weights ahead of time so Streamlit's `st.cache_resource` is ready before sharing the app.
- Keep `max_new_tokens` low (default 128) and `temperature=0` for the fastest, deterministic responses.

## Merging Adapters

Merge a LoRA adapter into full model weights using the helper script:

```bash
python scripts/merge_adapter.py --base-model "$LITTLEGPT_MODEL_ID" \
    --adapter adapters/my_adapter \
    --output merged-model
```

The resulting folder contains standard `transformers` weights that you can distribute or upload.

## Privacy

- No prompts, documents, or generations are sent to external services by default.
- RAG indices are kept locally. You control when to import/export adapters or weights.
- Set `LITTLEGPT_MODEL_ID` to a local path for fully offline usage.

## Testing

Run the smoke test after setup:

```bash
pytest -q
```

This checks that the base model loads and can generate a short response.

## Deployment Notes

- Provide Hugging Face tokens (if needed for gated models) in `.streamlit/secrets.toml`. See `.streamlit/secrets.toml.example`.
- To reset the environment, run `make clean`.
- Avoid committing adapters/merged weights; the `.gitignore` already covers the `adapters/` directory.
- The **Environment readiness** panel on the home page flags missing CUDA, bitsandbytes, or FAISS installs so you can fix them before shipping to a remote host.

## Hosting on Hugging Face Spaces

1. Create a new Space (`huggingface-cli repo create <org>/<space-name> --type=space --sdk=streamlit`).
2. Copy this repository into the Space (or push via Git) ensuring `requirements.txt`, `app.py`, and the `pages/` directory are included.
3. Optional: pre-upload adapters or quantized weights to the Space under `adapters/` so they are immediately available to users. You can export adapters from the **📦 Adapters** page.
4. Set environment variables or secrets (e.g. `HF_TOKEN`) under the Space's **Settings → Variables and secrets** if the base model is gated.
5. Trigger a rebuild; Streamlit will run `app.py` automatically. Use the Environment readiness section inside the app to verify bitsandbytes/FAISS status after deployment.

To publish a quantized or fine-tuned checkpoint back to the Hub, run `model.save_pretrained()` / `tokenizer.save_pretrained()` to emit a folder, then call `huggingface-cli upload` on the resulting directory.
