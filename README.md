---
title: Allu AI
emoji: 🔥
colorFrom: red
colorTo: yellow
sdk: streamlit
sdk_version: 1.41.1
app_file: app.py
pinned: false
short_description: A citation-grounded, agentic fan chatbot about Allu Arjun.
---

# Allu AI 🔥 — Icon Star Universe

A fan-made chatbot that knows everything about the Indian actor **Allu Arjun** — his films,
awards, dance, mass moments, and family legacy — and fetches **live news** when its own
knowledge runs out. Every answer is grounded in cited sources.

## What's inside

- **Agentic RAG** — retrieves from a 1,130-chunk knowledge base, and when a question needs
  current info (latest news, upcoming films), an agent decides to call a **live web-search tool**
  and answers from fresh results, citing them.
- **Hybrid retrieval + reranking** — dense (MiniLM) + BM25 keyword search fused with RRF, then a
  cross-encoder reranks the top candidates. 100% recall / 1.000 MRR on the retrieval eval.
- **Structure-aware corpus** — built from 25 multi-format Wikipedia pages (prose, infoboxes,
  tables) so tables and key-value facts stay intact.
- **Evidence-only answers** with inline `[n]` citations and honest abstention off-topic.
- **Multi-provider failover** — Groq → OpenRouter → Mistral → Gemini → Groq-8B, with a
  circuit-breaker router so the app stays up when a free-tier quota runs out.
- **Evals** — a 31-question end-to-end exam (factual / honesty / trap / boundary) plus an
  offline retrieval eval. `python evals/run_evals.py --evidence`.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add at least a [Groq API key](https://console.groq.com/keys)
(OpenRouter, Mistral, Gemini, and Tavily keys are optional and enable failover / better search):

```
GROQ_API_KEY=your_groq_api_key_here
```

```bash
streamlit run app.py
```

## Deploy (Hugging Face Spaces)

Push this repo to a Streamlit Space, then add `GROQ_API_KEY` (and any optional provider keys) under
**Settings → Repository secrets**. The Space reads them as environment variables automatically.

---

*A fan project. Not affiliated with Allu Arjun. Knowledge is current to its sources; live questions
are answered via web search.*
