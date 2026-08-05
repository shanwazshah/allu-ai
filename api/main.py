"""FastAPI service exposing the Allu AI RAG pipeline over HTTP.

The Streamlit UI and this API are peer adapters over `core.pipeline`, so both
share identical retrieval, guardrail, caching and agent behaviour.

Endpoints
    GET  /health          liveness + component status (corpus, providers, cache)
    POST /chat            full answer with sources and cost/trace metadata
    POST /chat/stream     token-by-token SSE stream
    POST /search          retrieval only -- inspect what RAG would ground on
    GET  /metrics         operational metrics (p50/p95 latency, cost, hit rate)
    GET  /traces          recent request traces
    GET  /traces/{id}     full span breakdown for one request
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

load_dotenv()

from core.observability import get_store
from core.pipeline import RAGPipeline

pipeline: RAGPipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models once at startup, not per request."""
    global pipeline
    pipeline = RAGPipeline(
        enable_cache=os.getenv("DISABLE_CACHE", "").lower() not in ("1", "true"),
        enable_guardrails=os.getenv("DISABLE_GUARDRAILS", "").lower() not in ("1", "true"),
        enable_web=os.getenv("DISABLE_WEB", "").lower() not in ("1", "true"),
    )
    yield


app = FastAPI(
    title="Allu AI API",
    description="Agentic, citation-grounded RAG service.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[Message] = Field(default_factory=list, max_length=20)
    evidence_mode: bool = True


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(default=4, ge=1, le=20)


def _require_pipeline():
    if pipeline is None:
        raise HTTPException(503, "pipeline still starting")
    return pipeline


@app.get("/health")
def health():
    if pipeline is None:
        return {"status": "starting"}
    return pipeline.health()


@app.post("/chat")
async def chat(req: ChatRequest):
    """Answer a question. Returns the answer plus sources and trace metadata."""
    p = _require_pipeline()
    history = [m.model_dump() for m in req.history]
    result = await asyncio.to_thread(p.run, req.question, history, req.evidence_mode)
    return result.as_dict()


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Server-sent events: `token` events, then one final `done` event."""
    p = _require_pipeline()
    history = [m.model_dump() for m in req.history]

    async def events():
        ctx = await asyncio.to_thread(p.prepare, req.question, history, req.evidence_mode)
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def produce():
            try:
                for token in p.stream(ctx):
                    loop.call_soon_threadsafe(queue.put_nowait, ("token", token))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("eos", None))

        task = asyncio.get_running_loop().run_in_executor(None, produce)
        chunks = []
        while True:
            kind, payload = await queue.get()
            if kind == "eos":
                break
            chunks.append(payload)
            yield f"event: token\ndata: {json.dumps({'text': payload})}\n\n"
        await task

        result = await asyncio.to_thread(p.finalize, ctx, "".join(chunks))
        yield f"event: done\ndata: {json.dumps(result.as_dict())}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/search")
async def search(req: SearchRequest):
    """Retrieval only -- see exactly what the RAG layer would ground on."""
    p = _require_pipeline()
    hits = await asyncio.to_thread(p.retriever.search, req.query, req.k)
    return {
        "query": req.query,
        "abstained": not hits,
        "hits": [
            {
                "id": h["chunk"].get("id"),
                "text": h["chunk"]["text"],
                "source": h["chunk"]["source"],
                "url": h["chunk"]["url"],
                "score": round(float(h["score"]), 4),
                "rerank_score": (round(float(h["ce"]), 4) if h.get("ce") is not None else None),
            }
            for h in hits
        ],
    }


@app.get("/metrics")
def metrics(limit: int = 500):
    """Operational metrics over recent traffic."""
    data = get_store().metrics(limit=limit)
    if pipeline is not None and pipeline.cache is not None:
        data["cache_runtime"] = pipeline.cache.stats()
    return data


@app.get("/traces")
def traces(limit: int = 20):
    return {"traces": get_store().recent(limit=limit)}


@app.get("/traces/{trace_id}")
def trace_detail(trace_id: str):
    import sqlite3

    store = get_store()
    with sqlite3.connect(store.path) as conn:
        row = conn.execute(
            "SELECT payload FROM traces WHERE trace_id = ?", (trace_id,)
        ).fetchone()
    if not row:
        raise HTTPException(404, "trace not found")
    return json.loads(row[0])


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    from fastapi.responses import JSONResponse

    return JSONResponse(
        status_code=500,
        content={"error": type(exc).__name__, "detail": str(exc)[:200]},
    )
