import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.retriever import Retriever

CASES_PATH = ROOT / "evals" / "retrieval_cases.json"


def evaluate(retriever, cases, hybrid, rerank):
    hits_at_k, reciprocal_ranks, abstain_ok, abstain_total = 0, [], 0, 0
    failures = []
    started = time.perf_counter()
    for case in cases:
        results = retriever.search(case["question"], hybrid=hybrid, rerank=rerank)
        got_ids = [r["chunk"]["id"] for r in results]
        if not case["relevant"]:
            abstain_total += 1
            if not got_ids:
                abstain_ok += 1
            else:
                failures.append((case["question"], f"expected abstain, got {got_ids}"))
            continue
        rank = next(
            (i for i, cid in enumerate(got_ids, 1) if cid in case["relevant"]), None
        )
        if rank:
            hits_at_k += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)
            failures.append(
                (case["question"], f"wanted {case['relevant']}, got {got_ids}")
            )
    answerable = len(cases) - abstain_total
    return {
        "recall@4": hits_at_k / answerable,
        "mrr": sum(reciprocal_ranks) / answerable,
        "abstention": f"{abstain_ok}/{abstain_total}",
        "ms_per_query": (time.perf_counter() - started) * 1000 / len(cases),
        "failures": failures,
    }


def main():
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    retriever = Retriever()
    print(f"{len(cases)} cases ({sum(1 for c in cases if not c['relevant'])} off-domain)\n")
    configs = [
        ("dense-only", False, False),
        ("hybrid (dense+BM25)", True, False),
        ("hybrid + rerank", True, True),
    ]
    for label, hybrid, rerank in configs:
        m = evaluate(retriever, cases, hybrid, rerank)
        print(f"{label:22} recall@4 {m['recall@4']:.2%}   MRR {m['mrr']:.3f}   "
              f"abstention {m['abstention']}   {m['ms_per_query']:.0f} ms/query")
        for question, why in m["failures"]:
            print(f"    MISS: {question[:55]} -> {why}")
    print()


if __name__ == "__main__":
    main()
