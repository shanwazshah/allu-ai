import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "corpus.json"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MIN_SCORE = 0.20


class Retriever:
    def __init__(self):
        self.chunks = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
        self.model = SentenceTransformer(EMBED_MODEL)
        embeddings = self.model.encode(
            [c["text"] for c in self.chunks], normalize_embeddings=True
        )
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def search(self, query, k=3):
        query_vec = self.model.encode([query], normalize_embeddings=True)
        scores, ids = self.index.search(query_vec, k)
        return [
            {"chunk": self.chunks[i], "score": float(s)}
            for s, i in zip(scores[0], ids[0])
            if i != -1
        ]
