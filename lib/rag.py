from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import streamlit as st

from .utils import chunk_text

try:  # pragma: no cover - Optional dependency
    import faiss  # type: ignore
except ImportError:  # pragma: no cover - Optional dependency
    faiss = None


@st.cache_resource(show_spinner="Loading embedding model...")
def _get_embedding_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    # Use GPU for embeddings only when available – models are light enough for CPU otherwise.
    try:  # pragma: no cover - torch optional during docs builds
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover
        device = "cpu"

    return SentenceTransformer(model_name, device=device)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    if not len(vectors):
        return vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


@dataclass(frozen=True)
class RAGConfig:
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 320
    overlap: int = 48


@dataclass
class RAGDocument:
    name: str
    chunk_indices: List[int]


class InMemoryRAG:
    """Simple in-memory vector store backed by FAISS when available."""

    def __init__(self, config: RAGConfig):
        self.config = config
        self._documents: Dict[str, RAGDocument] = {}
        self._chunk_texts: List[str] = []
        self._chunk_sources: List[str] = []
        self._embeddings: Optional[np.ndarray] = None
        self._index = None

    @property
    def document_count(self) -> int:
        return len(self._documents)

    @property
    def chunk_count(self) -> int:
        return len(self._chunk_texts)

    @property
    def documents(self) -> Dict[str, RAGDocument]:
        return self._documents

    def clear(self) -> None:
        self._documents.clear()
        self._chunk_texts.clear()
        self._chunk_sources.clear()
        self._embeddings = None
        if self._index is not None and faiss is not None:
            self._index.reset()
        self._index = None

    def _embedding_model(self):
        return _get_embedding_model(self.config.embed_model)

    def _ensure_index(self, dim: int) -> None:
        if faiss is None:
            return
        if self._index is None:
            self._index = faiss.IndexFlatIP(dim)
            if self._embeddings is not None and len(self._embeddings):
                self._index.add(self._embeddings.astype("float32"))

    def _append_embeddings(self, embeddings: np.ndarray) -> None:
        embeddings = embeddings.astype("float32")
        if self._embeddings is None:
            self._embeddings = embeddings
        else:
            self._embeddings = np.vstack([self._embeddings, embeddings])

        if faiss is not None:
            self._ensure_index(embeddings.shape[1])
            self._index.add(embeddings)

    def add_document(self, doc_key: str, name: str, text: str) -> Tuple[int, int]:
        """Add a document if it's not already cached. Returns (chunks_added, total_chunks)."""
        if doc_key in self._documents:
            return 0, self.chunk_count

        chunks = chunk_text(text, max_tokens=self.config.chunk_size, overlap=self.config.overlap)
        if not chunks:
            return 0, self.chunk_count

        embedder = self._embedding_model()
        embeddings = embedder.encode(
            chunks,
            batch_size=min(16, len(chunks)),
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        embeddings = _normalize(embeddings)

        start_idx = len(self._chunk_texts)
        new_indices = list(range(start_idx, start_idx + len(chunks)))

        self._chunk_texts.extend(chunks)
        self._chunk_sources.extend([name] * len(chunks))
        self._append_embeddings(embeddings)
        self._documents[doc_key] = RAGDocument(name=name, chunk_indices=new_indices)
        return len(chunks), self.chunk_count

    def iter_documents(self) -> Iterable[Tuple[str, RAGDocument]]:
        return self._documents.items()

    def get_document_chunks(self, name: str) -> List[str]:
        """Return all stored chunks for a document name in insertion order."""
        if not name:
            return []
        return [
            self._chunk_texts[idx]
            for idx, source in enumerate(self._chunk_sources)
            if source == name and 0 <= idx < len(self._chunk_texts)
        ]

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, str, float]]:
        if not self._chunk_texts:
            return []

        embedder = self._embedding_model()
        query_embedding = embedder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )
        query_embedding = _normalize(query_embedding)

        if faiss is not None and self._index is not None:
            scores, indices = self._index.search(query_embedding.astype("float32"), top_k)
            results: List[Tuple[str, str, float]] = []
            if indices is not None and len(indices) and len(indices[0]):
                for idx, score in zip(indices[0], scores[0]):
                    if idx is None or idx == -1:
                        continue
                    # Guard against stale or out-of-bounds indices
                    if not (0 <= int(idx) < len(self._chunk_texts)):
                        continue
                    j = int(idx)
                    results.append((self._chunk_sources[j], self._chunk_texts[j], float(score)))
            return results

        if self._embeddings is None:
            return []

        sims = np.dot(self._embeddings, query_embedding.squeeze(0))
        if sims.ndim == 0:
            sims = np.array([float(sims)])
        top_indices = sims.argsort()[::-1][:top_k]
        return [
            (self._chunk_sources[idx], self._chunk_texts[idx], float(sims[idx]))
            for idx in top_indices
            if sims[idx] > 0
        ]


def get_rag_store(config: RAGConfig) -> InMemoryRAG:
    key = (config.embed_model, config.chunk_size, config.overlap)
    store = st.session_state.get("rag_store")
    if store is None or st.session_state.get("rag_store_config") != key:
        store = InMemoryRAG(config=config)
        st.session_state["rag_store"] = store
        st.session_state["rag_store_config"] = key
        # Reset document cache to avoid stale references when configuration changes.
        st.session_state["rag_store_cache"] = {}
    return store
