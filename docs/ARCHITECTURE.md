# Allu AI — Architecture

A production-shaped, agentic RAG service. Answers are grounded in cited
evidence, the system calls a live web-search tool when its corpus cannot
answer, and every layer is measured by an automated eval suite that gates CI.

---

## 1. System shape

```
                        ┌──────────────────────────┐
   Streamlit UI ───────►│                          │
                        │   core/pipeline.py       │
   FastAPI  ───────────►│   (transport-agnostic)   │
   /chat /chat/stream   │                          │
   /search /metrics     └────────────┬─────────────┘
                                     │
   ┌─────────────┬────────────┬──────┴──────┬───────────────┬──────────────┐
   │ guardrails  │  semantic  │  retrieval  │  agentic web  │  provider    │
   │ in / out    │   cache    │  hybrid+RR  │     tool      │  failover    │
   └─────────────┴────────────┴─────────────┴───────────────┴──────────────┘
                                     │
                            observability (spans → SQLite)
```

The UI and the API are **peer adapters** over one pipeline object, so their
behaviour cannot drift. `core/` imports no web framework, which is what makes
it unit-testable in 0.5 s.

## 2. Request lifecycle

| # | Step | Module | Purpose |
|---|------|--------|---------|
| 1 | `guardrail_input` | `core/guardrails.py` | Block prompt injection, redact PII |
| 2 | `cache_lookup` | `core/cache.py` | Serve semantically equivalent repeats |
| 3 | `query_rewrite` | `core/pipeline.py` | Resolve pronouns in follow-ups (8B model) |
| 4 | `retrieve` | `rag/retriever.py` | Dense + BM25 → RRF → cross-encoder rerank |
| 5 | `agent_decision` | `core/pipeline.py` | Model decides whether to call the web tool |
| 6 | `tool_web_search` | `websearch.py` | Live results (DuckDuckGo, Tavily optional) |
| 7 | `build_prompt` | `prompts/` | Evidence-only prompt; retrieved text neutralised |
| 8 | `generate` | `providers.py` | Streamed answer, 5-provider circuit-breaker failover |
| 9 | `guardrail_output` | `core/guardrails.py` | Block system-prompt leaks, redact PII |
| 10 | cache write + trace | `core/observability.py` | Persist spans, cost, outcome |

Every step is a **span**: name, duration, status, metadata, and — for LLM calls
— token counts and estimated cost.

## 3. Retrieval design

* **Bi-encoder** `all-MiniLM-L6-v2` (384-d, L2-normalised) in a FAISS
  `IndexFlatIP` — exact search is correct at ~1.1 k chunks; ANN would only add
  error.
* **BM25** in parallel; the two rankings are merged with **Reciprocal Rank
  Fusion** (`k = 60`) because cosine and BM25 scores are not comparable scales.
* **Cross-encoder rerank** (`ms-marco-MiniLM-L-6-v2`) over the top-10 pool.
  Two-stage by design: cheap recall first, expensive precision second.
* **Abstention gate** — a calibrated dense-score floor returns *nothing* rather
  than answering off-topic.
* **Lite mode** (`DISABLE_RERANK=1`) drops the reranker for memory-constrained
  hosts; recall stays 100 %, ranking sharpness is what degrades.

Corpus: 1 130 chunks built by **structure-aware chunking** — prose split
recursively,每 table row kept whole, infobox grouped per page.

## 4. Two findings worth knowing

**Accuracy can reward hallucination.** A retrieval failure once still "passed"
because the model answered from pretraining memory, while a model that
faithfully abstained "failed". Accuracy and *faithfulness* must be measured
separately — hence the RAGAS-style metrics.

**Semantic caching is unsafe for factual QA without a guard.** Calibration
showed the classes overlap: `"Pushpa 2 release date"` vs `"Pushpa 1 release
date"` = **0.91** cosine, while a true paraphrase can be **0.64**. A pure
similarity threshold would serve a confidently wrong cached answer. Hits
therefore require similarity **and** matching *discriminative entities*
(numbers + proper nouns), which embeddings blur.

## 5. Measured results

| Metric | Value | Where |
|---|---|---|
| recall@4 / MRR | 100 % / 1.000 | `evals/gate_retrieval.py` |
| End-to-end exam | 31 / 31 | `evals/run_evals.py` |
| Faithfulness | 0.87 | `evals/ragas_metrics.py` |
| Answer relevancy | 1.00 | ″ |
| Context precision | 0.69 | ″ ← current improvement target |
| Context recall | 0.71 | ″ |
| Attack block rate | 100 % (15/15) | `evals/run_redteam.py` |
| False-positive rate | 0 % (0/10 benign) | ″ |
| PII redaction | 100 % (5/5) | ″ |
| Cost / query | ≈ $0.0006 | `/metrics` |
| p50 / p95 latency | ≈ 3.1 s / 11.6 s | `/metrics` |

Context precision at 0.69 says roughly a third of retrieved chunks are noise —
invisible to keyword evals, which only ask whether the *right* chunk is
present. That is the next optimisation.

## 6. Quality gates (CI)

`.github/workflows/evals.yml` runs on every push and PR:

1. **Red-team** — 100 % block rate, 0 false positives, 100 % PII redaction.
2. **Unit tests** — 25 tests, < 1 s.
3. **Retrieval gate** — fails the build if recall@4 < 95 % or abstention < 100 %.
4. **Docker build**.

Gates are offline, so they cost nothing and are deterministic.

## 7. Running it

```bash
docker compose up --build       # API :8000, UI :8501

# or locally
uvicorn api.main:app --reload   # API
streamlit run app.py            # UI

python evals/run_redteam.py     # safety
python evals/gate_retrieval.py  # retrieval
python evals/ragas_metrics.py   # RAG quality
pytest tests/ -q                # unit
```

## 8. Known limits

* Token counts are estimated (~4 chars/token); five providers do not expose
  usage uniformly on streamed responses.
* The LLM judge is itself fallible — raw claim-level verdicts are kept for
  inspection.
* FAISS flat index is in-memory; a persisted ANN index is the next step if the
  corpus grows an order of magnitude.
* The free DuckDuckGo backend can rate-limit; `TAVILY_API_KEY` upgrades it.
