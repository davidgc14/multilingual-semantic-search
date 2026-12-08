# ------------------------------------------------------------------
# Set Hugging Face cache BEFORE importing sentence_transformers
# ------------------------------------------------------------------
import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.parent
_HF_CACHE = _PROJECT_ROOT / "cache" / "huggingface"
_HF_CACHE.mkdir(parents=True, exist_ok=True)

# setdefault: respeta un HF_HOME ya definido por el usuario/shell
os.environ.setdefault("HF_HOME", str(_HF_CACHE))
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
# Redirige también la caché de sentence-transformers
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(_PROJECT_ROOT / "cache" / "embeddings"))

# ------------------------------------------------------------------
# Imports (sentence_transformers must come after the env vars above)
# ------------------------------------------------------------------
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

from .config import (
    EMBEDDING_MODEL,
    HF_CACHE_DIR,
    EMBEDDINGS_CACHE_DIR,
    STAGE1_K, STAGE2_K, STAGE3_K,
    FUSION_PRIMARY_WEIGHT, FUSION_SECONDARY_WEIGHT,
)
from .data_loader import load_corpus


@st.cache_resource(show_spinner=False)
def get_model() -> SentenceTransformer:
    """Load the embedding model, using the local cache/ directory first."""
    return SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu",
        cache_folder=str(EMBEDDINGS_CACHE_DIR),
    )


@st.cache_resource(show_spinner=False)
def get_corpus_cache(lang: str):
    """Return (titles, ids, embeddings)."""
    corpus = load_corpus(lang)
    titles = [r["title"] for r in corpus]
    ids = [r["id"] for r in corpus]
    model = get_model()
    embs = model.encode(
        [f"passage: {t}" for t in titles],
        normalize_embeddings=True, show_progress_bar=False, batch_size=64,
    )
    return titles, ids, np.array(embs, dtype="float32")


def _minmax(x: np.ndarray) -> np.ndarray:
    mn, mx = float(x.min()), float(x.max())
    return np.zeros_like(x) if mx - mn < 1e-9 else (x - mn) / (mx - mn)


def stage1_retrieval(query: str, lang: str, k: int = STAGE1_K) -> dict:
    model = get_model()
    titles, ids, corpus_embs = get_corpus_cache(lang)
    q_emb = model.encode([f"query: {query}"], normalize_embeddings=True,
                         show_progress_bar=False)[0]
    sims = corpus_embs @ q_emb
    top_idx = np.argsort(sims)[::-1][:k]
    return {
        "candidates": [(int(i), float(sims[i])) for i in top_idx],
        "titles": [titles[i] for i in top_idx],
        "ids": [ids[i] for i in top_idx],
        "corpus_size": len(titles),
    }


def stage2_fusion(query: str, lang: str, candidates: list, k: int = STAGE2_K) -> dict:
    model = get_model()
    titles, ids, corpus_embs = get_corpus_cache(lang)
    q_emb_alt = model.encode([f"job title: {query}"], normalize_embeddings=True,
                             show_progress_bar=False)[0]
    sims_alt = corpus_embs @ q_emb_alt

    idx = np.array([i for i, _ in candidates], dtype=int)
    primary = np.array([s for _, s in candidates])
    fused = (FUSION_PRIMARY_WEIGHT * _minmax(primary)
             + FUSION_SECONDARY_WEIGHT * _minmax(sims_alt[idx]))
    order = np.argsort(fused)[::-1][:k]
    top_idx = idx[order]
    return {
        "candidates": [(int(top_idx[j]), float(fused[order[j]])) for j in range(len(order))],
        "titles": [titles[top_idx[j]] for j in range(len(order))],
        "ids": [ids[top_idx[j]] for j in range(len(order))],
    }


def stage3_rerank(query: str, lang: str, candidates: list, k: int = STAGE3_K) -> dict:
    model = get_model()
    titles, ids, _ = get_corpus_cache(lang)
    idx = [i for i, _ in candidates]
    q_emb = model.encode([f"query: {query}"], normalize_embeddings=True,
                         show_progress_bar=False)[0]
    cand_embs = model.encode([f"job title: {titles[i]}" for i in idx],
                             normalize_embeddings=True, show_progress_bar=False)
    scores = cand_embs @ q_emb
    order = np.argsort(scores)[::-1][:k]
    top_idx = [idx[order[j]] for j in range(len(order))]
    return {
        "candidates": [(top_idx[j], float(scores[order[j]])) for j in range(len(order))],
        "titles": [titles[top_idx[j]] for j in range(len(order))],
        "ids": [ids[top_idx[j]] for j in range(len(order))],
    }