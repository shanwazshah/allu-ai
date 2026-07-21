"""Chunking strategies for the multi-format Allu Arjun dataset (data/dataset/).

Each strategy takes the list of page records (with `infobox`, `sections`,
`tables`) and returns a flat list of chunk dicts:
    {id, text, source, url, as_of, kind, section}

The naive family (fixed / recursive / semantic) flattens every page to one
linear text and splits blindly — so tables and infoboxes get shredded, which is
exactly the failure we want to measure. The structure-aware and proposition
strategies respect each data shape.
"""

import hashlib
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "dataset"
PROP_CACHE = ROOT / "data" / ".cache" / "propositions"

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


# ---------- loading & serialisation ----------

def load_pages():
    pages = []
    for path in sorted(DATASET.glob("*.json")):
        if path.name == "_manifest.json":
            continue
        pages.append(json.loads(path.read_text(encoding="utf-8")))
    return pages


def serialize_infobox(page):
    fields = [f"{k}: {v}" for k, v in page["infobox"].items() if v]
    if not fields:
        return None
    return f"[{page['title']} — Infobox] " + "; ".join(fields)


def serialize_row(page, headers, row):
    pairs = [
        f"{h}: {c}" for h, c in zip(headers, row) if c and h
    ]
    if not pairs:
        return None
    return f"[{page['title']} — Table] " + ", ".join(pairs)


def flatten_page(page):
    """One linear text blob per page (for the naive family)."""
    parts = []
    ib = serialize_infobox(page)
    if ib:
        parts.append(ib)
    for sec in page["sections"]:
        parts.append(f"[{page['title']} — {sec['section']}] {sec['text']}")
    for tbl in page["tables"]:
        for row in tbl["rows"]:
            line = serialize_row(page, tbl["headers"], row)
            if line:
                parts.append(line)
    return "\n\n".join(parts)


def _meta(page):
    return {"source": f"Wikipedia — {page['title']}", "url": page["url"], "as_of": page["as_of"]}


def _emit(chunks, text, page, kind, section):
    text = text.strip()
    if len(text) < 40:
        return
    chunks.append({"id": f"k{len(chunks) + 1:04d}", "text": text,
                   **_meta(page), "kind": kind, "section": section})


# ---------- splitters ----------

def split_fixed(text, size=800):
    return [text[i:i + size] for i in range(0, len(text), size)]


def split_recursive(text, size=700, overlap=100, seps=("\n\n", "\n", ". ", " ")):
    if len(text) <= size:
        return [text]
    # break into atomic pieces no larger than `size`
    pieces = [text]
    for sep in seps:
        nxt = []
        for p in pieces:
            if len(p) <= size:
                nxt.append(p)
            else:
                nxt.extend(x for x in p.split(sep) if x)
        pieces = nxt
    # greedily merge with overlap
    chunks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + len(p) + 1 > size:
            chunks.append(cur)
            cur = (cur[-overlap:] + " " + p) if overlap else p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def split_semantic(text, model, size=900, pct=25):
    sents = [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]
    if len(sents) <= 1:
        return [text]
    emb = model.encode(sents, normalize_embeddings=True)
    sims = [float(emb[i] @ emb[i + 1]) for i in range(len(sents) - 1)]
    threshold = sorted(sims)[max(0, int(len(sims) * pct / 100) - 1)]
    chunks, cur = [], sents[0]
    for i in range(1, len(sents)):
        if sims[i - 1] < threshold and len(cur) > 120 or len(cur) + len(sents[i]) > size:
            chunks.append(cur)
            cur = sents[i]
        else:
            cur = f"{cur} {sents[i]}"
    if cur:
        chunks.append(cur)
    return chunks


# ---------- strategies ----------

def chunk_fixed(pages, **_):
    chunks = []
    for page in pages:
        for piece in split_fixed(flatten_page(page)):
            _emit(chunks, piece, page, "mixed", "flattened")
    return chunks


def chunk_recursive(pages, **_):
    chunks = []
    for page in pages:
        for piece in split_recursive(flatten_page(page)):
            _emit(chunks, piece, page, "mixed", "flattened")
    return chunks


def chunk_semantic(pages, model=None, **_):
    chunks = []
    for page in pages:
        for piece in split_semantic(flatten_page(page), model):
            _emit(chunks, piece, page, "mixed", "flattened")
    return chunks


def chunk_structure_aware(pages, **_):
    chunks = []
    for page in pages:
        ib = serialize_infobox(page)
        if ib:
            _emit(chunks, ib, page, "infobox", "infobox")
        for sec in page["sections"]:
            body = f"[{page['title']} — {sec['section']}] {sec['text']}"
            for piece in split_recursive(body):
                _emit(chunks, piece, page, "prose", sec["section"])
        for tbl in page["tables"]:
            for row in tbl["rows"]:
                line = serialize_row(page, tbl["headers"], row)
                if line:
                    _emit(chunks, line, page, "table", "table")
    return chunks


def _propositions(text, complete):
    """LLM decomposition of prose into atomic facts, cached on disk."""
    PROP_CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]
    cache = PROP_CACHE / f"{key}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    reply = complete(
        "Break the passage into a JSON array of atomic, self-contained factual "
        "statements. Each must stand alone (resolve pronouns to full names) and "
        "state ONE fact. Output ONLY the JSON array.\n\nPassage:\n" + text[:2500]
    )
    props = []
    if reply:
        m = re.search(r"\[.*\]", reply, re.DOTALL)
        if m:
            try:
                props = [str(p) for p in json.loads(m.group(0)) if str(p).strip()]
            except Exception:
                props = []
    cache.write_text(json.dumps(props, ensure_ascii=False), encoding="utf-8")
    time.sleep(0.3)
    return props


def chunk_proposition(pages, complete=None, **_):
    chunks = []
    for page in pages:
        ib = serialize_infobox(page)
        if ib:
            _emit(chunks, ib, page, "infobox", "infobox")
        for sec in page["sections"]:
            for prop in _propositions(sec["text"], complete):
                _emit(chunks, f"[{page['title']}] {prop}", page, "proposition", sec["section"])
        for tbl in page["tables"]:
            for row in tbl["rows"]:
                line = serialize_row(page, tbl["headers"], row)
                if line:
                    _emit(chunks, line, page, "table", "table")
    return chunks


STRATEGIES = {
    "fixed": chunk_fixed,
    "recursive": chunk_recursive,
    "semantic": chunk_semantic,
    "structure": chunk_structure_aware,
    "proposition": chunk_proposition,
}
