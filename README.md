# Allu AI 🔥

A fan-made chatbot that knows everything about Allu Arjun — movies, awards, dance, and mass moments.

**Evidence Mode** (on by default): answers come only from a curated, source-attributed corpus
([data/corpus.json](data/corpus.json)) retrieved via FAISS + MiniLM embeddings, with inline
citations and honest abstention when the evidence doesn't cover a question. Toggle it off in the
sidebar for plain grounded-prompt mode. Run the eval suite with
`python evals/run_evals.py` (add `--evidence` to score Evidence Mode).

![Screenshot](screenshot.png)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your [Groq API key](https://console.groq.com/keys):

```
GROQ_API_KEY=your_groq_api_key_here
```

Run the app:

```bash
streamlit run app.py
```

*A fan project. Not affiliated with Allu Arjun.*
