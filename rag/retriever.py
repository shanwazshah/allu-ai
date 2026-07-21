import hashlib
import json
import os
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "corpus_prod.json"
CACHE_DIR = ROOT / "data" / ".cache"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MIN_DENSE_SCORE = 0.35
MIN_CE_SCORE = 0.0
CANDIDATES = 10
RRF_K = 60

def _rerank_enabled():
    # Lite mode: skip the cross-encoder reranker to cut memory on small hosts
    # (e.g. Streamlit Community Cloud). Hybrid retrieval alone still scores 100%
    # recall; the reranker only sharpens ranking. Set DISABLE_RERANK=1 to enable
    # lite mode. Read lazily so host secrets (bridged into env at runtime) apply.
    return os.getenv("DISABLE_RERANK", "").strip().lower() not in (
        "1", "true", "yes", "on",
    )


def _tokenize(text):
    return re.findall(r"\w+", text.lower())


class Retriever:
    def __init__(self, corpus_path=None):
        raw = (corpus_path or CORPUS_PATH).read_text(encoding="utf-8")
        self.chunks = json.loads(raw)
        texts = [c["text"] for c in self.chunks]
        self.model = SentenceTransformer(EMBED_MODEL)
        self.embeddings = self._load_embeddings(raw, texts)
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.index.add(self.embeddings)
        self.bm25 = BM25Okapi([_tokenize(t) for t in texts])
        self.reranker = CrossEncoder(RERANK_MODEL) if _rerank_enabled() else None

    def _load_embeddings(self, raw, texts):
        CACHE_DIR.mkdir(exist_ok=True)
        key = hashlib.sha256((EMBED_MODEL + raw).encode("utf-8")).hexdigest()[:16]
        cache = CACHE_DIR / f"embeddings-{key}.npy"
        if cache.exists():
            return np.load(cache)
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        np.save(cache, embeddings)
        return embeddings

    def search(self, query, k=4, hybrid=True, rerank=True, candidates=CANDIDATES):
        query_vec = self.model.encode([query], normalize_embeddings=True)
        n = min(candidates, len(self.chunks))
        dense_scores, dense_ids = self.index.search(query_vec, n)
        dense_scores, dense_ids = dense_scores[0], dense_ids[0]
        if dense_scores[0] < MIN_DENSE_SCORE:
            return []

        fused = {}
        for rank, i in enumerate(dense_ids):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + rank + 1)
        if hybrid:
            bm25_scores = self.bm25.get_scores(_tokenize(query))
            for rank, i in enumerate(np.argsort(bm25_scores)[::-1][:n]):
                if bm25_scores[i] > 0:
                    fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + rank + 1)

        candidates = sorted(fused, key=fused.get, reverse=True)
        if rerank and self.reranker is not None:
            ce_scores = self.reranker.predict(
                [(query, self.chunks[i]["text"]) for i in candidates]
            )
            order = sorted(
                ((i, ce) for i, ce in zip(candidates, ce_scores) if ce >= MIN_CE_SCORE),
                key=lambda p: -p[1],
            )[:k]
        else:
            order = [(i, None) for i in candidates[:k]]
        return [
            {
                "chunk": self.chunks[i],
                "score": float(self.embeddings[i] @ query_vec[0]),
                "rrf": fused[i],
                "ce": None if ce is None else float(ce),
            }
            for i, ce in order
        ]
