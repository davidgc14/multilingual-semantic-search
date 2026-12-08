import csv
from pathlib import Path

from .config import DATA_DIR


def _detect_columns(fieldnames: list[str]) -> tuple[str, str]:
    """Return (id_column, title_column) from a TSV header row."""
    keys = [f.lower() for f in fieldnames]
    id_candidates = ("c_id", "q_id", "id", "doc_id", "query_id")
    title_candidates = ("jobtitle", "job_title", "title", "text", "name")

    id_col = next((f for f in fieldnames if f.lower() in id_candidates), fieldnames[0])
    title_col = next(
        (f for f in fieldnames if f.lower() in title_candidates),
        fieldnames[1] if len(fieldnames) > 1 else fieldnames[0],
    )
    return id_col, title_col


def _read_tsv(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader)


def load_corpus(lang: str) -> list[dict]:
    """Return list of {id, title} from corpus_elements."""
    rows = _read_tsv(DATA_DIR / lang / "corpus_elements")
    if not rows:
        return []
    id_col, title_col = _detect_columns(list(rows[0].keys()))

    result = []
    for r in rows:
        title = (r.get(title_col) or "").strip()
        if not title:
            continue
        result.append({"id": str(r.get(id_col, "")).strip(), "title": title})
    return result


def load_queries(lang: str, limit: int | None = None) -> list[dict]:
    """Return list of {id, title} from queries."""
    path = DATA_DIR / lang / "queries"
    try:
        rows = _read_tsv(path)
    except FileNotFoundError:
        return []
    if not rows:
        return []
    id_col, title_col = _detect_columns(list(rows[0].keys()))

    result = []
    for r in rows:
        title = (r.get(title_col) or "").strip()
        if not title:
            continue
        result.append({"id": str(r.get(id_col, "")).strip(), "title": title})
    if limit is not None:
        result = result[:limit]
    return result


def load_qrels(lang: str) -> dict[str, list[tuple[str, int]]]:
    """Return {query_id: [(doc_id, relevance), ...]} from qrels.tsv (TREC format)."""
    path = DATA_DIR / lang / "qrels.tsv"
    try:
        with open(path, encoding="utf-8") as f:
            lines = [l for l in f.read().splitlines() if l.strip()]
    except FileNotFoundError:
        return {}

    result: dict[str, list[tuple[str, int]]] = {}
    for line in lines:
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            q_id, _, doc_id, rel = parts[0], parts[1], parts[2], int(parts[3])
        except ValueError:
            continue
        result.setdefault(q_id, []).append((doc_id, rel))
    return result