import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.retriever import Retriever

CASES = json.loads(
    (ROOT / "evals" / "answer_cases.json").read_text(encoding="utf-8")
)
CORPORA = {
    "clean (45 curated)": ROOT / "data" / "corpus.json",
    "wiki (auto-ingested)": ROOT / "data" / "corpus_wiki.json",
    "merged (curated + wiki)": ROOT / "data" / "corpus_merged.json",
}


def chunk_has(chunk_text, needles):
    low = chunk_text.lower()
    return all(n.lower() in low for n in needles)


def score(retriever, k, candidates):
    hits, rr, ab_ok, ab_total, misses = 0, [], 0, 0, []
    started = time.perf_counter()
    for case in CASES:
        results = retriever.search(case["q"], k=k, candidates=candidates)
        texts = [r["chunk"]["text"] for r in results]
        if not case["must_appear"]:
            ab_total += 1
            if not texts:
                ab_ok += 1
            else:
                misses.append((case["q"], "should have abstained"))
            continue
        rank = next(
            (i for i, t in enumerate(texts, 1) if chunk_has(t, case["must_appear"])),
            None,
        )
        if rank:
            hits += 1
            rr.append(1.0 / rank)
        else:
            rr.append(0.0)
            misses.append((case["q"], f"answer {case['must_appear']} not in top-{k}"))
    answerable = len(CASES) - ab_total
    return {
        "recall": hits / answerable,
        "mrr": sum(rr) / answerable,
        "abstain": f"{ab_ok}/{ab_total}",
        "ms": (time.perf_counter() - started) * 1000 / len(CASES),
        "misses": misses,
    }


def main():
    configs = sys.argv[1:] or ["default"]
    for corpus_label, path in CORPORA.items():
        n = len(json.loads(path.read_text(encoding="utf-8")))
        print(f"\n=== {corpus_label} : {n} chunks ===")
        retriever = Retriever(corpus_path=path)
        for cfg in configs:
            candidates = 10 if cfg == "default" else int(cfg)
            m = score(retriever, k=4, candidates=candidates)
            print(
                f"  pool={candidates:<3} recall {m['recall']:.2%}  MRR {m['mrr']:.3f}  "
                f"abstain {m['abstain']}  {m['ms']:.0f}ms"
            )
            if cfg == configs[-1]:
                for q, why in m["misses"]:
                    print(f"      MISS: {q[:52]} -> {why}")


if __name__ == "__main__":
    main()
