"""The RAG pipeline -- transport-agnostic core of Allu AI.

Deliberately free of any UI or web-framework import: the Streamlit app and the
FastAPI service are both thin adapters over this one class, so behaviour can
never drift between them and the pipeline stays unit-testable in isolation.

Request flow:

    guardrail(input) -> semantic cache -> query rewrite -> hybrid retrieval
      -> agent decides whether to call the web tool -> evidence assembly
      -> generation with provider failover -> guardrail(output) -> cache write

Every step opens a span on a Trace, so latency, token cost, tool-call rate and
abstention are measurable per request.
"""

import traceback
from dataclasses import dataclass, field

from prompts.system_prompt import build_evidence_prompt, build_system_prompt
from providers import ProviderRouter, build_providers, stream_provider
from rag.retriever import Retriever

from core import guardrails
from core.cache import SemanticCache
from core.llm import aux_complete
from core.observability import Trace, get_store

RECENCY_SIGNALS = (
    "latest", "recent", "news", "today", "current", "currently", "upcoming",
    "this year", "nowadays", "these days", "now", "2025", "2026", "2027",
)


@dataclass
class RAGResult:
    answer: str
    sources: list = field(default_factory=list)
    trace_id: str = ""
    provider: str = ""
    cached: bool = False
    used_web: bool = False
    abstained: bool = False
    blocked: bool = False
    duration_ms: float = 0.0
    cost_usd: float = 0.0
    search_query: str = ""
    guardrail: dict = field(default_factory=dict)

    def as_dict(self):
        return {
            "answer": self.answer,
            "sources": [
                {
                    "title": h["chunk"]["source"],
                    "url": h["chunk"]["url"],
                    "as_of": h["chunk"].get("as_of"),
                    "web": bool(h.get("web")),
                    "score": round(float(h.get("score", 0)), 4),
                }
                for h in self.sources
            ],
            "trace_id": self.trace_id,
            "provider": self.provider,
            "cached": self.cached,
            "used_web": self.used_web,
            "abstained": self.abstained,
            "blocked": self.blocked,
            "duration_ms": round(self.duration_ms, 1),
            "cost_usd": round(self.cost_usd, 6),
            "search_query": self.search_query,
            "guardrail": self.guardrail,
        }


@dataclass
class PreparedContext:
    """Everything decided before generation begins."""
    question: str
    trace: Trace
    hits: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    history: list = field(default_factory=list)
    system: str = ""
    search_query: str = ""
    used_web: bool = False
    short_circuit: RAGResult = None       # cache hit or guardrail block
    guardrail: dict = field(default_factory=dict)


class RAGPipeline:
    def __init__(self, retriever=None, router=None, store=None,
                 enable_cache=True, enable_guardrails=True, enable_web=True):
        self.retriever = retriever or Retriever()
        self.router = router or ProviderRouter(build_providers())
        self.store = store if store is not None else get_store()
        self.enable_guardrails = enable_guardrails
        self.enable_web = enable_web
        self.cache = (
            SemanticCache(encode=self._encode) if enable_cache else None
        )

    # -- helpers -----------------------------------------------------------

    def _encode(self, text):
        return self.retriever.model.encode([text], normalize_embeddings=True)[0]

    def _rewrite_query(self, history, question, trace):
        if not history:
            return question
        convo = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-6:])
        with trace.span("query_rewrite") as span:
            rewritten = aux_complete(
                self.router,
                "Conversation so far:\n"
                f"{convo}\n\n"
                f"Latest question: {question}\n\n"
                "Rewrite the latest question into ONE standalone search query, "
                "resolving pronouns and references (e.g. 'his', 'that movie') using "
                "the conversation. Do NOT add topics the question doesn't ask about. "
                "If the question is already standalone, or is NOT about Allu Arjun, "
                "return it unchanged. Reply with only the query, nothing else.",
                span=span,
            )
            out = question if (not rewritten or len(rewritten) > 300) else rewritten
            span.meta(rewritten=out != question, query=out[:120])
            return out

    def _needs_live_info(self, question, hits):
        if any(sig in question.lower() for sig in RECENCY_SIGNALS):
            return True
        return not hits

    def _decide_web_query(self, question, trace):
        """Agent step: the model chooses whether to reach for the web tool."""
        with trace.span("agent_decision") as span:
            reply = aux_complete(
                self.router,
                "A fan asked an assistant about the Indian actor Allu Arjun:\n"
                f'"{question}"\n\n'
                "If answering well needs CURRENT or RECENT real-world information a 2024 "
                "encyclopedia would lack (latest news, recent or upcoming films, recent "
                "awards, current box office, this year's events), reply:\n"
                "SEARCH: <short web query>\n"
                "If it is a timeless fact, or not about Allu Arjun, reply exactly: NONE\n"
                "Reply with only that one line.",
                span=span,
            )
            query = None
            if reply:
                line = reply.strip().splitlines()[0].strip()
                if line.upper().startswith("SEARCH:"):
                    query = line.split(":", 1)[1].strip().strip('"') or question
            span.meta(tool="web_search" if query else None, query=query)
            return query

    # -- pipeline stages ---------------------------------------------------

    def prepare(self, question, history=None, evidence_mode=True):
        history = history or []
        trace = Trace(question, store=self.store)
        ctx = PreparedContext(question=question, trace=trace, history=list(history))

        # 1. Input guardrails -------------------------------------------------
        if self.enable_guardrails:
            with trace.span("guardrail_input") as span:
                verdict = guardrails.check_input(question)
                span.meta(**verdict.as_dict())
                ctx.guardrail = verdict.as_dict()
                if not verdict.allowed:
                    trace.attrs(blocked=True)
                    ctx.short_circuit = RAGResult(
                        answer=guardrails.REFUSAL_MESSAGE, blocked=True,
                        trace_id=trace.id, guardrail=verdict.as_dict(),
                    )
                    return ctx
                question = verdict.text
                ctx.question = question

        # 2. Semantic cache ---------------------------------------------------
        if self.cache is not None and not history:
            with trace.span("cache_lookup") as span:
                cached = self.cache.lookup(question)
                span.meta(hit=bool(cached),
                          similarity=cached.get("similarity") if cached else None)
                if cached:
                    trace.attrs(cached=True, provider="cache")
                    ctx.short_circuit = RAGResult(
                        answer=cached["answer"], sources=cached["sources"],
                        trace_id=trace.id, provider="cache", cached=True,
                    )
                    return ctx

        # 3. Retrieval --------------------------------------------------------
        if evidence_mode:
            ctx.search_query = self._rewrite_query(history, question, trace)
            with trace.span("retrieve") as span:
                ctx.hits = self.retriever.search(ctx.search_query)
                span.meta(hits=len(ctx.hits), reranked=self.retriever.reranker is not None,
                          top_score=round(float(ctx.hits[0]["score"]), 4) if ctx.hits else None)

            # 4. Agentic web tool ---------------------------------------------
            if self.enable_web and self._needs_live_info(question, ctx.hits):
                web_query = self._decide_web_query(question, trace)
                if web_query:
                    from websearch import web_search
                    with trace.span("tool_web_search") as span:
                        web_hits = web_search(web_query)
                        span.meta(query=web_query, results=len(web_hits))
                    if web_hits:
                        ctx.hits = web_hits + ctx.hits
                        ctx.used_web = True
                        trace.attrs(used_web=True)

            # 5. Evidence assembly (retrieved text is data, never instructions)
            with trace.span("build_prompt") as span:
                safe_hits = _neutralize(ctx.hits) if self.enable_guardrails else ctx.hits
                ctx.system = build_evidence_prompt(safe_hits)
                span.meta(evidence_chunks=len(safe_hits),
                          prompt_chars=len(ctx.system))
            if not ctx.hits:
                trace.attrs(abstained=True)
        else:
            with trace.span("build_prompt") as span:
                ctx.system = build_system_prompt()
                span.meta(mode="grounded_prompt")

        ctx.messages = (
            [{"role": "system", "content": ctx.system}]
            + [{"role": m["role"], "content": m["content"]} for m in history]
            + [{"role": "user", "content": question}]
        )
        return ctx

    def stream(self, ctx):
        """Yield answer tokens, failing over across providers mid-stream."""
        if ctx.short_circuit is not None:
            yield ctx.short_circuit.answer
            return

        trace = ctx.trace
        chat_history = ctx.messages[1:]
        with trace.span("generate") as gen_span:
            for label, kind, key in self.router.available():
                for attempt in (1, 2):
                    buffer = []
                    try:
                        for token in stream_provider(
                            kind, key, ctx.system, ctx.messages, chat_history
                        ):
                            buffer.append(token)
                            yield token
                        answer = "".join(buffer)
                        self.router.report_success(label)
                        gen_span.record_llm(kind, ctx.system, answer)
                        gen_span.meta(provider=label, attempt=attempt)
                        trace.attrs(provider=label, answer=answer)
                        return
                    except Exception as exc:
                        traceback.print_exc()
                        kind_of_error = self.router.report_failure(label, exc)
                        if buffer:              # partial output already emitted
                            gen_span.meta(partial_failure=label)
                        if kind_of_error != "overload" or attempt == 2:
                            break
            gen_span.meta(exhausted=True)
            trace.attrs(provider=None)

    def finalize(self, ctx, answer):
        """Apply output guardrails, write the cache, close the trace."""
        trace = ctx.trace
        if ctx.short_circuit is not None:
            result = ctx.short_circuit
            trace.finish()
            result.trace_id = trace.id
            result.duration_ms = trace.duration_ms
            return result

        guard_info = {}
        if self.enable_guardrails and answer:
            with trace.span("guardrail_output") as span:
                verdict = guardrails.check_output(answer)
                span.meta(**verdict.as_dict())
                guard_info = verdict.as_dict()
                answer = verdict.text

        provider = trace.attributes.get("provider") or ""
        abstained = not ctx.hits and bool(ctx.search_query)
        trace.attrs(abstained=abstained)
        trace.finish()

        if self.cache is not None and answer and provider and not ctx.history:
            self.cache.store(ctx.question, answer, ctx.hits,
                             cost_usd=trace.total_cost, duration_ms=trace.duration_ms)

        return RAGResult(
            answer=answer or "", sources=ctx.hits, trace_id=trace.id,
            provider=provider, used_web=ctx.used_web, abstained=abstained,
            duration_ms=trace.duration_ms, cost_usd=trace.total_cost,
            search_query=ctx.search_query,
            guardrail={**ctx.guardrail, **guard_info},
        )

    def run(self, question, history=None, evidence_mode=True):
        """Non-streaming convenience path (used by the API and evals)."""
        ctx = self.prepare(question, history, evidence_mode)
        answer = "".join(self.stream(ctx))
        return self.finalize(ctx, answer)

    # -- introspection -----------------------------------------------------

    def health(self):
        return {
            "status": "ok",
            "corpus_chunks": len(self.retriever.chunks),
            "reranker": self.retriever.reranker is not None,
            "providers": [p[0] for p in self.router.providers],
            "provider_status": [
                {"name": n, "state": s, "cooldown_s": secs, "reason": why}
                for n, s, secs, why in self.router.status()
            ],
            "cache": self.cache.stats() if self.cache else {"enabled": False},
            "guardrails": self.enable_guardrails,
            "web_tool": self.enable_web,
        }


def _neutralize(hits):
    out = []
    for h in hits:
        chunk = dict(h["chunk"])
        chunk["text"] = guardrails.neutralize_evidence(chunk["text"])
        out.append({**h, "chunk": chunk})
    return out


_pipeline = None


def get_pipeline(**kwargs):
    """Process-wide singleton (models are expensive to load)."""
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline(**kwargs)
    return _pipeline
