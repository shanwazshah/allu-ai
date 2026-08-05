"""Semantic response cache.

An exact-match cache is nearly useless for chat: "who directed Arya?" and
"Arya director?" are different strings but the same question. This cache keys
on the *embedding* of the question, so semantically equivalent queries hit.
Cache hits skip retrieval, reranking, and generation entirely -- the single
biggest lever on both latency and LLM spend.

The retriever's embedding model is reused, so a hit costs one small local
encode and no API call.
"""

import re
import time

import numpy as np

# Calibrated on paraphrase vs distinct-question pairs (see docs/CALIBRATION.md).
# The two classes OVERLAP on cosine alone -- "Pushpa 2 release date" and
# "Pushpa 1 release date" score 0.91 while a true paraphrase can score 0.64 --
# so similarity is paired with an entity guard below.
DEFAULT_THRESHOLD = 0.88
DEFAULT_TTL_SECONDS = 24 * 3600
DEFAULT_MAX_ENTRIES = 500

_NUMBER_RE = re.compile(r"\d+")
_PROPER_RE = re.compile(r"\b[A-Z][a-zA-Z]{2,}\b")

# Capitalised words that are grammar, not identity. Filtering by word rather
# than by position matters: "Arya director?" starts with the entity itself.
_CAP_STOPWORDS = {
    "what", "who", "when", "where", "why", "how", "which", "whose",
    "is", "are", "was", "were", "do", "does", "did", "can", "could",
    "would", "should", "will", "the", "and", "but", "for", "his", "her",
    "their", "tell", "give", "list", "name", "show", "explain", "describe",
    "best", "top", "any", "all", "some", "latest", "recent", "about",
    "please", "hey", "also", "more", "much", "many", "there", "this", "that",
}


def discriminative_entities(question):
    """Tokens that change *which* fact is being asked for.

    Numbers ("Pushpa 2", "2024") and proper nouns carry the identity of a
    question, and embeddings blur exactly those tokens -- "Pushpa 1" and
    "Pushpa 2" sit at 0.91 cosine. Comparing them separately keeps the cache
    from serving a confidently wrong answer.
    """
    text = question or ""
    proper = {
        w.lower() for w in _PROPER_RE.findall(text)
        if w.lower() not in _CAP_STOPWORDS
    }
    return set(_NUMBER_RE.findall(text)) | proper


class SemanticCache:
    def __init__(self, encode, threshold=DEFAULT_THRESHOLD,
                 ttl=DEFAULT_TTL_SECONDS, max_entries=DEFAULT_MAX_ENTRIES):
        """`encode` maps a string to a normalized vector (the RAG embedder)."""
        self.encode = encode
        self.threshold = threshold
        self.ttl = ttl
        self.max_entries = max_entries
        self._vectors = None      # (n, dim) matrix of cached question vectors
        self._entries = []        # parallel list of cached payloads
        self.hits = 0
        self.misses = 0
        self.entity_blocks = 0
        self.cost_saved_usd = 0.0
        self.latency_saved_ms = 0.0

    def _purge_expired(self):
        now = time.time()
        keep = [i for i, e in enumerate(self._entries) if now - e["stored_at"] < self.ttl]
        if len(keep) != len(self._entries):
            self._entries = [self._entries[i] for i in keep]
            self._vectors = self._vectors[keep] if keep else None

    def lookup(self, question):
        """Return a cached payload for a semantically equivalent question."""
        self._purge_expired()
        if not self._entries:
            self.misses += 1
            return None
        vec = np.asarray(self.encode(question), dtype="float32").reshape(-1)
        sims = self._vectors @ vec
        entities = discriminative_entities(question)

        # Walk candidates by similarity so an entity-blocked near-match can't
        # mask a genuine paraphrase ranked just below it.
        for idx in np.argsort(sims)[::-1]:
            score = float(sims[idx])
            if score < self.threshold:
                break
            entry = self._entries[int(idx)]
            if entry["entities"] != entities:
                self.entity_blocks += 1     # e.g. "Pushpa 2" vs "Pushpa 1"
                continue
            entry["hit_count"] += 1
            self.hits += 1
            self.cost_saved_usd += entry.get("cost_usd", 0.0)
            self.latency_saved_ms += entry.get("duration_ms", 0.0)
            return {
                **entry,
                "similarity": round(score, 4),
                "matched_question": entry["question"],
            }
        self.misses += 1
        return None

    def store(self, question, answer, sources, cost_usd=0.0, duration_ms=0.0):
        vec = np.asarray(self.encode(question), dtype="float32").reshape(1, -1)
        entry = {
            "question": question,
            "answer": answer,
            "sources": sources,
            "entities": discriminative_entities(question),
            "cost_usd": cost_usd,
            "duration_ms": duration_ms,
            "stored_at": time.time(),
            "hit_count": 0,
        }
        if self._vectors is None:
            self._vectors = vec
        else:
            self._vectors = np.vstack([self._vectors, vec])
        self._entries.append(entry)
        if len(self._entries) > self.max_entries:      # simple FIFO eviction
            drop = len(self._entries) - self.max_entries
            self._entries = self._entries[drop:]
            self._vectors = self._vectors[drop:]

    def clear(self):
        self._vectors, self._entries = None, []

    def stats(self):
        total = self.hits + self.misses
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
            "entity_blocks": self.entity_blocks,
            "cost_saved_usd": round(self.cost_saved_usd, 6),
            "latency_saved_ms": round(self.latency_saved_ms, 1),
            "threshold": self.threshold,
        }
