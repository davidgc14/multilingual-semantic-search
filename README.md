# Cascade Retrieval

A three-stage information retrieval pipeline for multilingual semantic search.

[**Jump into the live demo**](https://cascade-retrieval.streamlit.app)  
**Thesis:** [Intelligent Job Title Matching (UNED, 2026)](https://github.com/davidgc14/TalentCLEF-TaskA)

---

## What this is

This repository implements a classic IR cascade for semantic search over a multilingual job-title corpus. Given a query in English, the system retrieves and ranks the most relevant job titles in a target language.

The architecture is domain-agnostic. Job title matching is the demonstration task; the same pipeline applies to any semantic retrieval problem where a bi-encoder can be trained or a pre-trained multilingual encoder can be leveraged.

---

## Architecture

```
Query (EN)
  ↓
┌─────────────────────────────────────────────────────────────┐
│ Stage 1 · Candidate generation                              │
│   Bi-encoder embeds the query and all corpus documents.     │
│   Cosine similarity selects the top-K candidates.           │
│   → top 50                                                  │
└─────────────────────────────────────────────────────────────┘
  ↓
┌─────────────────────────────────────────────────────────────┐
│ Stage 2 · Score fusion                                      │
│   Two independent similarity signals are combined:          │
│     score = α · sim(query_prefix) + β · sim(title_prefix)   │
│   Weighted sum reduces single-signal bias.                  │
│   → top 10                                                  │
└─────────────────────────────────────────────────────────────┘
  ↓
┌─────────────────────────────────────────────────────────────┐
│ Stage 3 · Re-ranking                                        │
│   Finalists are re-encoded with refined prompts and         │
│   re-scored against the original query embedding.           │
│   → top 5                                                   │
└─────────────────────────────────────────────────────────────┘
  ↓
Ranked results with similarity scores
```

### Why a cascade?

Single-stage dense retrieval is fast but imprecise. Cross-encoder re-ranking is precise but slow — one forward pass per candidate, which becomes prohibitive when the corpus has thousands of documents. A cascade exploits the asymmetry: cheap recall at Stage 1, expensive precision at Stage 3. Only the top-K candidates ever see the expensive stage.

This is a standard pattern in modern search systems (used by ColBERT, SPLADE, and most production hybrid retrievers). The thesis this repo is based on applies it to multilingual job title matching, where fine-tuned bi-encoders beat a single multilingual baseline by a significant margin.

---

## Results

The original system (3-model ensemble + cross-encoder re-ranking) placed **3rd postion** in the [TalentCLEF 2025 Task A](https://talentclef.github.io/talentclef/) evaluation.

| Metric | Language | Dataset | Score |
|---|---|---|---|
| MAP | Spanish (es-es) | Test | **0.497** |
| MAP | English (en-en) | Test | **0.551** |
| MAP | German (de-de) | Test | **0.508** |

The thesis contains the full ablation study, fusion weight optimization, and error analysis. The link is at the top of this README.

---

## The demo

The Streamlit demo is a **simplified single-model version** of the full system. It runs on CPU, on free-tier hosting, with a single multilingual encoder (`intfloat/multilingual-e5-small`, ~470 MB). It keeps the cascade shape and demonstrates the retrieval quality of a small multilingual encoder on real data.

---

## Repository structure

```
cascade-retrieval/
├── app.py                    # Streamlit frontend
├── src/
│   ├── config.py             # Paths, model names, hyperparameters
│   ├── data_loader.py        # Load corpus, queries, qrels (TSV)
│   └── pipeline.py           # Model loading, three stages
├── data/
│   ├── english/
│   │   ├── corpus_elements   # doc_id, jobtitle
│   │   ├── queries           # query_id, jobtitle
│   │   └── qrels.tsv         # TREC format: query_id 0 doc_id rel
│   ├── spanish/
│   ├── german/
│   └── chinese/
├── cache/                    # Model cache (gitignored)
├── requirements.txt
└── packages.txt              # System packages for Streamlit Cloud
```

---

## Run locally

```bash
git clone https://github.com/davidgc14/cascade-retrieval.git
cd cascade-retrieval

python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

pip install -r requirements.txt

streamlit run app.py
```

The app runs on `http://localhost:8501`. On first launch, the embedding model is downloaded to `cache/huggingface/` and each corpus is encoded once. Subsequent launches load the model from cache (~2-3 seconds) and re-encode the corpus on the fly.

### System requirements

- Python 3.11+ (tested on 3.14 on Streamlit Cloud)
- ~1 GB of RAM at runtime
- `libgomp1` for `faiss-cpu` (installed automatically on Streamlit Cloud via `packages.txt`)

---

## Data format

Each language directory under `data/` contains:

- `corpus_elements` — TSV with header `c_id\tjobtitle`. One row per document in the corpus.
- `queries` — TSV with header `q_id\tjobtitle`. One row per query. In the demo, only English queries are exposed in the UI.
- `qrels.tsv` — TREC-format relevance judgments. Columns: `query_id`, iteration (always `0`), `doc_id`, `relevance`. Used for evaluation, not by the app at runtime.

The sample data is a curated subset of the TalentCLEF 2025 Task A dataset. See the thesis repository for the full corpus and the competition train/dev/test splits.

---

## Pipeline details

### Stage 1 — Candidate generation

Each document is embedded once per language using the `passage:` prefix (standard for E5-style models). The query is embedded with the `query:` prefix. Similarity is cosine (dot product of L2-normalized vectors). The top-K by similarity are kept.

`STAGE1_K` defaults to 50. With a corpus of ~10k documents per language, this is cheap; with 1M+ documents, a proper ANN index (FAISS, hnswlib, or a managed vector DB) would replace the brute-force dot product.

### Stage 2 — Score fusion

Two independent similarity signals are computed:

- `sim_primary`: query embedded with `query:` prefix, compared to `passage:`-embedded documents.
- `sim_secondary`: query embedded with `job title:` prefix, compared to the same `passage:`-embedded documents.

Each signal is min-max normalized within the candidate set, then combined:

```
fused = 0.6 * sim_primary + 0.4 * sim_secondary
```

The weights are a simplification of the WSum fusion used in the thesis, where each of the three fine-tuned bi-encoders has an optimized weight derived from validation MAP. In the demo, the two signals come from the same model but different prompt prefixes, which produces a similar diversification effect at a fraction of the cost.

`STAGE2_K` defaults to 10.

### Stage 3 — Re-ranking

The finalists are re-embedded with `job title:` prefix, then re-scored against the query embedding. This is a light-weight substitute for a cross-encoder: it re-evaluates candidates in a different embedding context without the computational cost of a full cross-attention pass.

`STAGE3_K` defaults to 5. When the target language is English and the top result is an exact match of the query, it is dropped so the user still sees 5 distinct results.

---

## Attribution

Built by [David García Curbelo](https://github.com/davidgc14) as a demonstration of the cascade architecture from his MSc thesis at UNED (2026).

The job title data is derived from the TalentCLEF 2025 Task A dataset. See the [thesis repository](https://github.com/davidgc14/TalentCLEF-TaskA) for licensing and citation details.