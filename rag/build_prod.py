"""Production corpus = hand-curated fact-cards + structure-aware dataset chunks.

Curated cards (data/corpus.json) carry thin-coverage FAQ facts; structure-aware
chunks (data/chunked/corpus_structure.json) add broad, format-preserving
coverage (every table row, infobox, prose section). Near-duplicate structure
chunks are dropped against the curated cards.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CURATED = ROOT / "data" / "corpus.json"
STRUCTURE = ROOT / "data" / "chunked" / "corpus_structure.json"
OUT = ROOT / "data" / "corpus_prod.json"


def shingles(text, size=6):
    toks = re.findall(r"\w+", text.lower())
    return {" ".join(toks[i:i + size]) for i in range(len(toks) - size + 1)}


def main():
    curated = json.loads(CURATED.read_text(encoding="utf-8"))
    structure = json.loads(STRUCTURE.read_text(encoding="utf-8"))
    curated_sh = [shingles(c["text"]) for c in curated]

    merged, kept, dropped = list(curated), 0, 0
    for ch in structure:
        sh = shingles(ch["text"])
        if sh and any(
            len(sh & cs) / max(1, min(len(sh), len(cs))) > 0.5 for cs in curated_sh
        ):
            dropped += 1
            continue
        merged.append(ch)
        kept += 1

    OUT.write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"curated {len(curated)} + structure {kept} kept ({dropped} near-dups dropped) "
          f"= {len(merged)} -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
