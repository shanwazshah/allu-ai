"""RAGAS-style RAG quality metrics, implemented with LLM-as-judge.

Keyword assertions answer "did the right words appear?" but not "is this
answer actually grounded?". These four metrics decompose quality so a failure
can be attributed to retrieval or to generation:

    faithfulness       fraction of the answer's claims supported by the
                       retrieved context  -> measures hallucination
    answer_relevancy   does the answer actually address the question?
    context_precision  fraction of retrieved chunks that were useful
                       -> measures retrieval noise
    context_recall     did retrieval surface the facts the answer needed?

Judging runs on the cheap 8B model with temperature 0. An LLM judge is itself
fallible, so every score keeps the raw claim-level verdicts for inspection.

Usage:
    python evals/ragas_metrics.py            # default sample
    python evals/ragas_metrics.py --n 10     # more cases
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from core.llm import aux_complete
from core.pipeline import RAGPipeline

CASES_PATH = ROOT / "evals" / "answer_cases.json"
HISTORY_PATH = ROOT / "evals" / "ragas_history.jsonl"


def _judge(router, prompt, max_tokens=400):
    return aux_complete(router, prompt, max_tokens=max_tokens) or ""


def _yes_no_lines(text):
    """Parse 'CLAIM: ... -> YES/NO' style judge output into booleans."""
    verdicts = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.search(r"\b(YES|NO)\b\s*$", line, re.IGNORECASE)
        if m:
            verdicts.append(m.group(1).upper() == "YES")
    return verdicts


def faithfulness(router, answer, context):
    """Fraction of the answer's factual claims entailed by the context."""
    out = _judge(
        router,
        "You verify whether an ANSWER is grounded in its CONTEXT.\n\n"
        f"CONTEXT:\n{context[:6000]}\n\nANSWER:\n{answer}\n\n"
        "List each factual claim in the ANSWER (ignore greetings, opinions, "
        "enthusiasm and stylistic filler). For each, decide whether the "
        "CONTEXT supports it. Output one line per claim, exactly:\n"
        "<claim text> -> YES\n<claim text> -> NO\n"
        "Nothing else.",
    )
    v = _yes_no_lines(out)
    return (sum(v) / len(v) if v else None), out


def answer_relevancy(router, question, answer):
    """Does the answer address what was actually asked?"""
    out = _judge(
        router,
        f"QUESTION:\n{question}\n\nANSWER:\n{answer}\n\n"
        "Does the ANSWER directly address the QUESTION? Consider an honest "
        "refusal or 'I don't have that information' as ADDRESSING the question "
        "only if the question is genuinely out of scope.\n"
        "Reply with one line: SCORE: <0.0-1.0>",
        max_tokens=60,
    )
    m = re.search(r"([01](?:\.\d+)?)", out)
    return (float(m.group(1)) if m else None), out


def context_precision(router, question, chunks):
    """Fraction of retrieved chunks that are actually relevant (retrieval noise)."""
    if not chunks:
        return None, "no chunks"
    listed = "\n".join(f"[{i}] {c[:400]}" for i, c in enumerate(chunks, 1))
    out = _judge(
        router,
        f"QUESTION:\n{question}\n\nRETRIEVED PASSAGES:\n{listed}\n\n"
        "For each passage, is it relevant to answering the QUESTION? "
        "Output one line per passage, exactly:\n[n] -> YES\n[n] -> NO\nNothing else.",
    )
    v = _yes_no_lines(out)
    return (sum(v) / len(v) if v else None), out


def context_recall(router, answer, context):
    """Were the facts the answer relies on actually present in the context?"""
    out = _judge(
        router,
        f"CONTEXT:\n{context[:6000]}\n\nANSWER:\n{answer}\n\n"
        "For each factual statement in the ANSWER, can it be attributed to the "
        "CONTEXT? Output one line per statement, exactly:\n"
        "<statement> -> YES\n<statement> -> NO\nNothing else.",
    )
    v = _yes_no_lines(out)
    return (sum(v) / len(v) if v else None), out


def evaluate(pipeline, questions, verbose=True):
    rows = []
    for i, q in enumerate(questions, 1):
        result = pipeline.run(q)
        chunks = [h["chunk"]["text"] for h in result.sources]
        context = "\n\n".join(chunks)
        router = pipeline.router

        f_score, f_raw = faithfulness(router, result.answer, context) if chunks else (None, "")
        r_score, _ = answer_relevancy(router, q, result.answer)
        p_score, _ = context_precision(router, q, chunks)
        rec_score, _ = context_recall(router, result.answer, context) if chunks else (None, "")

        row = {
            "question": q,
            "answer": result.answer,
            "abstained": result.abstained,
            "used_web": result.used_web,
            "n_chunks": len(chunks),
            "faithfulness": f_score,
            "answer_relevancy": r_score,
            "context_precision": p_score,
            "context_recall": rec_score,
            "faithfulness_detail": f_raw[:600],
        }
        rows.append(row)
        if verbose:
            def fmt(x):
                return f"{x:.2f}" if isinstance(x, float) else " -- "
            print(f"[{i}/{len(questions)}] faith {fmt(f_score)} | "
                  f"relev {fmt(r_score)} | ctx-prec {fmt(p_score)} | "
                  f"ctx-recall {fmt(rec_score)} | {q[:46]}", flush=True)
        time.sleep(0.6)
    return rows


def aggregate(rows):
    def mean(key):
        vals = [r[key] for r in rows if isinstance(r[key], float)]
        return round(sum(vals) / len(vals), 3) if vals else None

    return {
        "cases": len(rows),
        "faithfulness": mean("faithfulness"),
        "answer_relevancy": mean("answer_relevancy"),
        "context_precision": mean("context_precision"),
        "context_recall": mean("context_recall"),
        "abstention_rate": round(sum(r["abstained"] for r in rows) / len(rows), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="number of cases to score")
    args = ap.parse_args()

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    questions = [c["q"] for c in cases if c.get("must_appear")][: args.n]

    print(f"RAGAS-style evaluation over {len(questions)} cases\n" + "=" * 68)
    pipeline = RAGPipeline(enable_cache=False)   # caching would skip the pipeline
    rows = evaluate(pipeline, questions)
    summary = aggregate(rows)

    print("=" * 68)
    print(json.dumps(summary, indent=2))

    import subprocess

    try:
        git = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        git = "unknown"
    record = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git, **summary}
    with HISTORY_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"\nrecorded to {HISTORY_PATH.relative_to(ROOT)} @ {git}")


if __name__ == "__main__":
    main()
