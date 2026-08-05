"""Tracing, token-cost accounting, and metrics for the RAG pipeline.

Every request produces a Trace made of nested Spans (retrieve, rerank, agent
decision, web search, generate, guardrail...). Each span records duration,
status, and arbitrary metadata; LLM spans additionally record token usage and
an estimated cost. Traces are persisted to SQLite so latency/cost/quality can
be queried after the fact -- the same job a hosted tool like Langfuse does,
kept local so the app has no external dependency.
"""

import json
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("TRACE_DB", ROOT / "data" / "traces.db"))

# Public list prices (USD per 1M tokens) used to estimate spend. Free tiers cost
# nothing today; costing them anyway shows what the workload would cost at scale.
PRICES = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "nvidia/nemotron-3-super-120b-a12b:free": (0.0, 0.0),
    "mistral-small-latest": (0.10, 0.30),
    "gemini-flash-latest": (0.075, 0.30),
}
DEFAULT_PRICE = (0.50, 0.75)

# Tokens are estimated from characters: production would read provider usage
# fields, but streaming responses do not expose them uniformly across our five
# providers, so we use the standard ~4-chars-per-token approximation.
CHARS_PER_TOKEN = 4


def estimate_tokens(text):
    return max(1, len(text or "") // CHARS_PER_TOKEN)


def estimate_cost(model, prompt_tokens, completion_tokens):
    price_in, price_out = PRICES.get(model, DEFAULT_PRICE)
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000


class Span:
    def __init__(self, trace, name, parent=None):
        self.trace = trace
        self.name = name
        self.parent = parent
        self.id = uuid.uuid4().hex[:12]
        self.started = time.perf_counter()
        self.duration_ms = None
        self.status = "ok"
        self.error = None
        self.metadata = {}
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost_usd = 0.0
        self.model = None

    def meta(self, **kwargs):
        self.metadata.update(kwargs)
        return self

    def record_llm(self, model, prompt_text, completion_text):
        """Attach token usage + estimated cost for an LLM call."""
        self.model = model
        self.prompt_tokens = estimate_tokens(prompt_text)
        self.completion_tokens = estimate_tokens(completion_text)
        self.cost_usd = estimate_cost(model, self.prompt_tokens, self.completion_tokens)
        return self

    def close(self, status="ok", error=None):
        if self.duration_ms is None:
            self.duration_ms = (time.perf_counter() - self.started) * 1000
            self.status = status
            self.error = error

    def as_dict(self):
        return {
            "span_id": self.id,
            "parent_id": self.parent.id if self.parent else None,
            "name": self.name,
            "duration_ms": round(self.duration_ms or 0, 2),
            "status": self.status,
            "error": self.error,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": self.cost_usd,
            "metadata": self.metadata,
        }


class Trace:
    """One end-to-end request. Use `with trace.span("name") as s:` per step."""

    def __init__(self, question, store=None):
        self.id = uuid.uuid4().hex[:16]
        self.question = question
        self.started_at = time.time()
        self.started = time.perf_counter()
        self.duration_ms = None
        self.spans = []
        self._stack = []
        self.attributes = {}
        self.store = store

    @contextmanager
    def span(self, name):
        parent = self._stack[-1] if self._stack else None
        span = Span(self, name, parent)
        self.spans.append(span)
        self._stack.append(span)
        try:
            yield span
        except Exception as exc:
            span.close(status="error", error=f"{type(exc).__name__}: {exc}")
            raise
        else:
            span.close()
        finally:
            if self._stack and self._stack[-1] is span:
                self._stack.pop()

    def attrs(self, **kwargs):
        self.attributes.update(kwargs)
        return self

    @property
    def total_cost(self):
        return sum(s.cost_usd for s in self.spans)

    @property
    def total_tokens(self):
        return sum(s.prompt_tokens + s.completion_tokens for s in self.spans)

    def finish(self):
        if self.duration_ms is None:
            self.duration_ms = (time.perf_counter() - self.started) * 1000
            if self.store:
                self.store.save(self)
        return self

    def as_dict(self):
        return {
            "trace_id": self.id,
            "question": self.question,
            "started_at": self.started_at,
            "duration_ms": round(self.duration_ms or 0, 2),
            "total_cost_usd": self.total_cost,
            "total_tokens": self.total_tokens,
            "attributes": self.attributes,
            "spans": [s.as_dict() for s in self.spans],
        }

    def summary(self):
        """Compact one-line-per-step view, handy for logs and debugging."""
        lines = [f"trace {self.id} | {round(self.duration_ms or 0)}ms | "
                 f"${self.total_cost:.6f} | {self.question[:60]!r}"]
        for s in self.spans:
            depth = 0
            node = s
            while node.parent:
                depth += 1
                node = node.parent
            lines.append(
                f"  {'  ' * depth}{s.name:<22} {round(s.duration_ms or 0):>6}ms "
                f"{s.status}" + (f"  {s.metadata}" if s.metadata else "")
            )
        return "\n".join(lines)


class TraceStore:
    """SQLite-backed trace persistence + metric aggregation."""

    def __init__(self, path=DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._lock, self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    started_at REAL,
                    question TEXT,
                    duration_ms REAL,
                    total_cost_usd REAL,
                    total_tokens INTEGER,
                    cached INTEGER DEFAULT 0,
                    provider TEXT,
                    used_web INTEGER DEFAULT 0,
                    abstained INTEGER DEFAULT 0,
                    blocked INTEGER DEFAULT 0,
                    payload TEXT
                )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS spans (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT,
                    name TEXT,
                    duration_ms REAL,
                    status TEXT,
                    model TEXT,
                    cost_usd REAL
                )"""
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id)")

    def save(self, trace):
        a = trace.attributes
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO traces VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    trace.id, trace.started_at, trace.question,
                    round(trace.duration_ms or 0, 2), trace.total_cost,
                    trace.total_tokens, int(bool(a.get("cached"))),
                    a.get("provider"), int(bool(a.get("used_web"))),
                    int(bool(a.get("abstained"))), int(bool(a.get("blocked"))),
                    json.dumps(trace.as_dict()),
                ),
            )
            conn.executemany(
                "INSERT OR REPLACE INTO spans VALUES (?,?,?,?,?,?,?)",
                [
                    (s.id, trace.id, s.name, round(s.duration_ms or 0, 2),
                     s.status, s.model, s.cost_usd)
                    for s in trace.spans
                ],
            )

    def metrics(self, limit=500):
        """Aggregate operational metrics over the most recent traces."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM traces ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()
            if not rows:
                return {"requests": 0}
            durations = sorted(r["duration_ms"] for r in rows)
            n = len(durations)
            cached = sum(r["cached"] for r in rows)
            step_rows = conn.execute(
                """SELECT name, COUNT(*) n, AVG(duration_ms) avg_ms
                   FROM spans WHERE trace_id IN
                   (SELECT trace_id FROM traces ORDER BY started_at DESC LIMIT ?)
                   GROUP BY name ORDER BY avg_ms DESC""",
                (limit,),
            ).fetchall()
        return {
            "requests": n,
            "latency_ms": {
                "p50": round(durations[int(n * 0.50)], 1),
                "p95": round(durations[min(n - 1, int(n * 0.95))], 1),
                "max": round(durations[-1], 1),
            },
            "cost_usd": {
                "total": round(sum(r["total_cost_usd"] for r in rows), 6),
                "avg_per_query": round(sum(r["total_cost_usd"] for r in rows) / n, 6),
            },
            "tokens_avg": round(sum(r["total_tokens"] for r in rows) / n, 1),
            "cache": {
                "hits": cached,
                "hit_rate": round(cached / n, 3),
            },
            "web_tool_call_rate": round(sum(r["used_web"] for r in rows) / n, 3),
            "abstention_rate": round(sum(r["abstained"] for r in rows) / n, 3),
            "blocked_rate": round(sum(r["blocked"] for r in rows) / n, 3),
            "providers": _count(rows, "provider"),
            "steps": [
                {"name": r["name"], "calls": r["n"], "avg_ms": round(r["avg_ms"], 1)}
                for r in step_rows
            ],
        }

    def recent(self, limit=20):
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """SELECT trace_id, started_at, question, duration_ms,
                          total_cost_usd, cached, provider, used_web
                   FROM traces ORDER BY started_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def _count(rows, key):
    out = {}
    for r in rows:
        val = r[key] or "unknown"
        out[val] = out.get(val, 0) + 1
    return out


_store = None


def get_store():
    global _store
    if _store is None:
        _store = TraceStore()
    return _store
