import random
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Cascade Retrieval",
    page_icon="🔎",
    layout="centered",
)

st.markdown(
    """
    <style>
      /* Hide Streamlit chrome — same overrides as the RAG demo */
      #MainMenu { visibility: hidden; }
      header[data-testid="stHeader"] { visibility: hidden; }
      footer { visibility: hidden; }
      .stDeployButton { display: none; }
      [data-testid="stSidebar"] { display: none; }
      [data-testid="stSidebarCollapsedControl"] { display: none; }
      [data-testid="stStatusWidget"] { display: none; }
      .stApp > footer { display: none; }
      .viewerBadge_container__1QSob { display: none; }
      #viewerBadge { display: none; }
      [class*="viewerBadge"] { display: none; }
      [class*="StreamlitFooter"] { display: none; }
      .block-container { padding-top: 1.5rem; padding-bottom: 1.5rem; }

      /* Result row: title on the left, score on the right */
      .result-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 16px;
        padding: 12px 16px;
        margin-bottom: 6px;
        border-radius: 10px;
        background: #ffffff;
        border: 1px solid #f0eee8;
      }
      .result-row .title {
        font-weight: 550;
      }
      .result-row .rank {
        color: #6b7280;
        font-weight: 500;
        margin-right: 8px;
      }
      .result-row .score {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.88rem;
        color: #6b7280;
        flex-shrink: 0;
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
# Preload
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
# Header
# ------------------------------------------------------------------
head_left, head_right = st.columns([4, 1], vertical_alignment="center")
with head_left:
    st.markdown("### Multilingual Job Title Search")
    st.caption(
        "A three-stage retrieval pipeline: dense retrieval → ranking fusion → re-ranking."
    )
with head_right:
    with st.popover("ℹ️ Info", use_container_width=True):
        st.markdown(
            "**What is this?**\n\n"
            "A semantic search engine that retrieves job titles across languages "
            "using a classic IR cascade.\n"
            "Single-model simplification of the original system, which placed **3rd "
            "position** in TalentCLEF 2025.\n\n"
            "**The pipeline**\n\n"
            "1. **Candidate generation** — a bi-encoder embeds the query and every "
            "candidate; cosine similarity selects the top 50.\n"
            "2. **Score fusion** — two independent similarity signals are combined "
            "via weighted sum to reduce single-signal bias.\n"
            "3. **Re-ranking** — the top 10 are re-encoded with refined prompts and "
            "re-scored for final selection.\n\n"
            "---\n\n"
            "[Thesis repository](https://github.com/davidgc14/TalentCLEF-TaskA)  \n"
            "*Built by David García Curbelo*"
        )


# ------------------------------------------------------------------
# Session state defaults
# ------------------------------------------------------------------
defaults = {
    "query_input": "",
    "last_processed_key": ("", ""),
    "last_pill": None,
    "pending_query": None,
    "reset_pills": False,
    "force_run": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ------------------------------------------------------------------
# Sample pills (always in English)
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _sample_english_titles(n: int = 4, seed: int = 42) -> list[str]:
    queries = load_queries("english", limit=500)
    titles = [q["title"] for q in queries]
    if len(titles) <= n:
        return titles
    rng = random.Random(seed)
    return rng.sample(titles, n)


# Reset the pills widget BEFORE instantiating it, if a click just happened
if st.session_state.reset_pills:
    st.session_state.sample_pills = None
    st.session_state.reset_pills = False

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
    if selected and selected != st.session_state.last_pill:
        st.session_state.last_pill = selected
        st.session_state.pending_query = selected
        st.session_state.reset_pills = True
        st.rerun()
    elif selected is None:
        st.session_state.last_pill = None

# Apply pending_query to the text input BEFORE instantiating it
if st.session_state.pending_query:
    st.session_state.query_input = st.session_state.pending_query
    st.session_state.force_run = True
    st.session_state.pending_query = None


# ------------------------------------------------------------------
# Single row: [text] [language] [button]
# ------------------------------------------------------------------
LANG_SHORT = {"english": "EN", "spanish": "ES", "german": "DE", "chinese": "ZH"}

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
# Decide whether to run
# ------------------------------------------------------------------
current = (query or "").strip()
current_key = (current, lang_key)

should_run = False
if current:
    if (
        submitted
        or current_key != st.session_state.last_processed_key
        or st.session_state.force_run
    ):
        should_run = True
# Always reset force_run after evaluating it
st.session_state.force_run = False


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

    if lang_key == "english" and results:
        if results[0][0].strip().lower() == current.lower():
            results = results[1:]

    results = results[:STAGE3_K]

    st.markdown(f"### Top {len(results)} retrieved")

    for rank, (title, (_, score)) in enumerate(results, start=1):
        st.markdown(
            f"""
            <div class="result-row">
              <div class="title"><span class="rank">{rank}.</span>{title}</div>
              <div class="score">{score:.3f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )