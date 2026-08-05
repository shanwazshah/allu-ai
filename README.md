---
title: Allu AI
emoji: 🔥
colorFrom: red
colorTo: yellow
sdk: streamlit
sdk_version: 1.41.1
app_file: app.py
pinned: false
short_description: A citation-grounded, agentic RAG service with eval-gated CI.
---

# Allu AI 🔥 — Production-Grade Agentic RAG

A citation-grounded question-answering service. It answers **only** from
retrieved evidence, calls a **live web-search tool** when its corpus can't
answer, defends against prompt injection, and every layer is measured by an
automated eval suite that **gates CI**.

Demonstrated on a knowledge base about the Indian actor Allu Arjun — the
pipeline itself is domain-agnostic.

📘 **[Project documentation (PDF)](docs/AlluAI_Project_Documentation.pdf)** — overview,
detail and deep dive &nbsp;·&nbsp; 📐 **[Architecture](docs/ARCHITECTURE.md)** &nbsp;·&nbsp;
🎯 **[Threshold calibration](docs/CALIBRATION.md)** &nbsp;·&nbsp;
📚 **[All docs](docs/)**

---

## What makes it production-grade

| Capability | Implementation |
|---|---|
| **Decoupled core** | `core/` has no UI/web imports; Streamlit + FastAPI are peer adapters that cannot drift |
| **HTTP service** | FastAPI: `/chat`, `/chat/stream` (SSE), `/search`, `/health`, `/metrics`, `/traces` |
| **Observability** | Per-step spans → SQLite; p50/p95 latency, token cost, tool-call & abstention rates |
| **Semantic caching** | Embedding-keyed, with an entity guard that prevents wrong cached answers |
| **Guardrails** | Prompt-injection blocking, PII redaction, leak protection, evidence neutralisation |
| **Hybrid retrieval** | Dense (MiniLM+FAISS) + BM25 → RRF → cross-encoder rerank |
| **Agentic tool use** | Model decides when to call live web search; skips it for timeless facts |
| **Resilience** | 5-provider circuit-breaker failover with error-classified cooldowns |
| **Eval-gated CI** | Red-team, unit, and retrieval-regression gates on every PR |
| **Containerised** | Dockerfile + compose, models baked in, non-root, healthchecked |

## Measured results

```
recall@4 / MRR         100%  / 1.000      end-to-end exam        31/31
faithfulness           0.87                answer relevancy      1.00
context precision      0.69                context recall        0.71
attack block rate      100% (15/15)        false positives       0% (0/10)
PII redaction          100% (5/5)          cost / query          ~$0.0006
```

## Quick start

```bash
docker compose up --build
```

API on `:8000`, UI on `:8501`. Or run locally:

```bash
python -m venv .venv
pip install -r requirements.txt        # UI + core + evals
pip install -r requirements-api.txt    # adds FastAPI/uvicorn for the API
cp .env.example .env                   # add GROQ_API_KEY

uvicorn api.main:app --reload     # API
streamlit run app.py              # UI
```

```bash
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"question":"Who directed Arya?"}'
```

## Evaluation

```bash
pytest tests/ -q                # 25 unit tests, <1s
python evals/run_redteam.py     # adversarial safety (CI gate)
python evals/gate_retrieval.py  # retrieval regression (CI gate)
python evals/ragas_metrics.py   # faithfulness / precision / recall
python evals/run_evals.py --evidence   # 31-case end-to-end exam
```

## Two findings worth reading

**Accuracy can reward hallucination.** A retrieval failure still "passed"
because the model answered from pretraining memory, while a model that
faithfully abstained "failed". Accuracy and faithfulness must be measured
separately.

**Semantic caching is unsafe for factual QA without a guard.** `"Pushpa 2
release date"` vs `"Pushpa 1 release date"` scores **0.91** cosine while a true
paraphrase scores **0.64** — a similarity threshold alone would serve a
confidently wrong cached answer. Cache hits therefore require matching
*discriminative entities* (numbers, proper nouns) as well.

## Configuration

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Required; the rest are optional |
| `OPENROUTER_API_KEY` / `MISTRAL_API_KEY` / `GEMINI_API_KEY` | Fallback providers |
| `TAVILY_API_KEY` | Better web search (defaults to keyless DuckDuckGo) |
| `DISABLE_RERANK=1` | Lite mode — halves memory, keeps 100% recall |
| `DISABLE_CACHE` / `DISABLE_GUARDRAILS` / `DISABLE_WEB` | Feature flags |

---

*A fan project. Not affiliated with Allu Arjun.*
