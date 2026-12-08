import random
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Job Title Matching",
    page_icon="🎯",
    layout="centered",
)

st.markdown(
    """
    <style>
      #MainMenu { visibility: hidden; }
      header[data-testid="stHeader"] { visibility: hidden; }
      footer { visibility: hidden; }
      .stDeployButton { display: none; }
      [data-testid="stSidebar"] { display: none; }
      [data-testid="stSidebarCollapsedControl"] { display: none; }
      [data-testid="stStatusWidget"] { visibility: hidden; }
      .stApp > footer { display: none; }
      [class*="viewerBadge"] { display: none; }
      [class*="StreamlitFooter"] { display: none; }
      .block-container { padding-top: 1.5rem; padding-bottom: 1.5rem; }

      /* Estilo de score alineado a la derecha, tipo tabla */
      .score-cell {
        text-align: right;
        margin: 0;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.88rem;
        color: #6b7280;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

from src.config import LANGUAGES, STAGE1_K, STAGE2_K, STAGE3_K
from src.pipeline import (
    get_model, get_corpus_cache,
    stage1_retrieval, stage2_fusion, stage3_rerank,
)
from src.data_loader import load_queries


# ------------------------------------------------------------------
# Precarga (antes de pintar cualquier UI)
# ------------------------------------------------------------------
if "app_ready" not in st.session_state:
    with st.spinner("Loading embedding model…"):
        get_model()

    loaded: list[str] = []
    for i, lang in enumerate(LANGUAGES, 1):
        with st.spinner(f"Encoding corpus {i}/{len(LANGUAGES)}: {LANGUAGES[lang]}…"):
            try:
                get_corpus_cache(lang)
                loaded.append(lang)
            except FileNotFoundError:
                pass

    st.session_state.available_langs = loaded
    st.session_state.app_ready = True

if not st.session_state.available_langs:
    st.error(
        "No corpus data found. Expecting `data/<language>/corpus_elements` and "
        "`data/<language>/queries` TSV files."
    )
    st.stop()


# ------------------------------------------------------------------
# Cabecera
# ------------------------------------------------------------------
head_left, head_right = st.columns([4, 1], vertical_alignment="center")
with head_left:
    st.markdown("### Intelligent Job Title Matching")
    st.caption(
        "Type a job title in English. Pick a target language for the results."
    )
with head_right:
    with st.popover("ℹ️ Info", use_container_width=True):
        st.markdown(
            "**Simplified demo.** The original thesis placed **3rd globally** in "
            "TalentCLEF 2025 with a 3-model cascade + cross-encoder re-ranking. "
            "This demo reproduces the *shape* of that pipeline with a single "
            "multilingual encoder.\n\n"
            "**Model:** `intfloat/multilingual-e5-small` (CPU-only).\n\n"
            "**Queries:** English job titles.\n\n"
            "**Results:** matched against the corpus of the selected target language.\n\n"
            "**Pipeline:** dense retrieval → ranking fusion → re-ranking.\n\n"
            "---\n\n"
            "[Thesis repository](https://github.com/davidgc14/TalentCLEF-TaskA)  \n"
            "*Built by David García Curbelo*"
        )


# ------------------------------------------------------------------
# Pills de ejemplo (siempre en inglés)
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _sample_english_titles(n: int = 4, seed: int = 42) -> list[str]:
    queries = load_queries("english", limit=500)
    titles = [q["title"] for q in queries]
    if len(titles) <= n:
        return titles
    rng = random.Random(seed)
    return rng.sample(titles, n)


samples = _sample_english_titles()
if samples:
    st.caption("Try one of these English queries:")
    selected = st.pills(
        "Samples",
        samples,
        selection_mode="single",
        label_visibility="collapsed",
        key="sample_pills",
    )
    if selected and selected != st.session_state.get("last_pill"):
        st.session_state.last_pill = selected
        st.session_state.query_input = selected
    elif selected is None:
        st.session_state.last_pill = None


# ------------------------------------------------------------------
# Fila única: [texto] [idioma (segmented)] [botón]
# ------------------------------------------------------------------
if "query_input" not in st.session_state:
    st.session_state.query_input = ""
if "last_processed_key" not in st.session_state:
    st.session_state.last_processed_key = ("", "")

LANG_SHORT = {
    "english": "EN",
    "spanish": "ES",
    "german": "DE",
    "chinese": "ZH",
}

col_q, col_l, col_b = st.columns([3, 2, 1], vertical_alignment="bottom")
with col_q:
    query = st.text_input(
        "Job title (in English)",
        placeholder="e.g. data scientist, nurse, software engineer",
        label_visibility="collapsed",
        key="query_input",
    )
with col_l:
    lang_key = st.segmented_control(
        "Target language",
        options=st.session_state.available_langs,
        format_func=lambda k: LANG_SHORT.get(k, k.upper()),
        default=st.session_state.available_langs[0],
        label_visibility="collapsed",
        key="lang_selector",
    )
    if lang_key is None:
        lang_key = st.session_state.available_langs[0]
with col_b:
    submitted = st.button("Search", type="primary", use_container_width=True)


# ------------------------------------------------------------------
# Decidir si ejecutar
# ------------------------------------------------------------------
current = (query or "").strip()
current_key = (current, lang_key)

should_run = False
if current:
    if submitted or current_key != st.session_state.last_processed_key:
        should_run = True


# ------------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------------
if should_run:
    st.session_state.last_processed_key = current_key

    fetch_k = STAGE3_K + 1 if lang_key == "english" else STAGE3_K

    with st.status("Running 3-stage pipeline…", expanded=True) as status:
        st.write("• **Stage 1 · Dense retrieval**")
        s1 = stage1_retrieval(current, lang_key, STAGE1_K)
        st.write(f"→ Retrieved {len(s1['candidates'])} candidates from {s1['corpus_size']:,}")

        st.write("• **Stage 2 · Ranking fusion**")
        s2 = stage2_fusion(current, lang_key, s1["candidates"], STAGE2_K)
        st.write(f"→ Kept top {len(s2['candidates'])} after fusion")

        st.write("• **Stage 3 · Re-ranking**")
        s3 = stage3_rerank(current, lang_key, s2["candidates"], fetch_k)
        st.write(f"→ Selected top {min(fetch_k, len(s3['candidates']))}")

        status.update(label="Pipeline complete", state="complete", expanded=False)

    results = list(zip(s3["titles"], s3["candidates"]))

    # Si target = inglés y el top-1 coincide exactamente con la query, se descarta
    if lang_key == "english" and results:
        if results[0][0].strip().lower() == current.lower():
            results = results[1:]

    results = results[:STAGE3_K]

    st.markdown(f"### Top {len(results)} matches")

    for rank, (title, (_, score)) in enumerate(results, start=1):
        col_title, col_score = st.columns([7, 1.5], vertical_alignment="center")
        with col_title:
            st.markdown(f"**{rank}.** {title}")
        with col_score:
            st.markdown(
                f"<p class='score-cell'>{score:.3f}</p>",
                unsafe_allow_html=True,
            )