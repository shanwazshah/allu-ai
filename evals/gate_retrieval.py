"""Retrieval regression gate for CI.

Scores the production corpus with the corpus-agnostic answer-presence eval and
exits non-zero if recall@4 or off-domain abstention falls below threshold, so a
chunking, embedding or threshold change cannot silently degrade retrieval.

    python evals/gate_retrieval.py --min-recall 0.95 --min-abstention 1.0
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.corpus_ab import CASES, score          # reuse the existing scorer
from rag.retriever import Retriever

HISTORY = ROOT / "evals" / "retrieval_history.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-recall", type=float, default=0.95)
    ap.add_argument("--min-mrr", type=float, default=0.85)
    ap.add_argument("--min-abstention", type=float, default=1.0)
    ap.add_argument("--corpus", default=str(ROOT / "data" / "corpus_prod.json"))
    args = ap.parse_args()

    retriever = Retriever(corpus_path=Path(args.corpus))
    m = score(retriever, k=4, candidates=10)

    ab_hits, ab_total = (int(x) for x in m["abstain"].split("/"))
    abstention = ab_hits / ab_total if ab_total else 1.0

    print("=" * 62)
    print(f"corpus          {Path(args.corpus).name}  ({len(retriever.chunks)} chunks)")
    print(f"reranker        {'on' if retriever.reranker else 'off (lite mode)'}")
    print(f"recall@4        {m['recall']:.1%}   (gate >= {args.min_recall:.0%})")
    print(f"MRR             {m['mrr']:.3f}   (gate >= {args.min_mrr:.2f})")
    print(f"abstention      {m['abstain']}   (gate >= {args.min_abstention:.0%})")
    print(f"latency         {m['ms']:.0f} ms/query")
    print("=" * 62)
    for q, why in m["misses"]:
        print(f"  MISS: {q[:52]} -> {why}")

    failures = []
    if m["recall"] < args.min_recall:
        failures.append(f"recall@4 {m['recall']:.1%} < {args.min_recall:.0%}")
    if m["mrr"] < args.min_mrr:
        failures.append(f"MRR {m['mrr']:.3f} < {args.min_mrr:.2f}")
    if abstention < args.min_abstention:
        failures.append(f"abstention {abstention:.0%} < {args.min_abstention:.0%}")

    try:
        import subprocess

        git = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        git = "unknown"
    with HISTORY.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git,
            "chunks": len(retriever.chunks), "reranker": bool(retriever.reranker),
            "recall": m["recall"], "mrr": m["mrr"], "abstention": abstention,
            "ms_per_query": round(m["ms"], 1),
        }) + "\n")

    if failures:
        print("\nGATE FAILED:")
        for f_ in failures:
            print("  " + f_)
        return 1
    print("\nGATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
