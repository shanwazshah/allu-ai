import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CURATED = ROOT / "data" / "corpus.json"
WIKI = ROOT / "data" / "corpus_wiki.json"
OUT = ROOT / "data" / "corpus_merged.json"


def normalize(text):
    return re.sub(r"\W+", "", text.lower())


def shingles(text, size=6):
    tokens = re.findall(r"\w+", text.lower())
    return {" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def main():
    curated = json.loads(CURATED.read_text(encoding="utf-8"))
    wiki = json.loads(WIKI.read_text(encoding="utf-8"))

    # Curated cards come first — they are high-signal and win ties.
    merged = list(curated)
    curated_shingles = [shingles(c["text"]) for c in curated]

    kept, dropped = 0, 0
    for w in wiki:
        w_sh = shingles(w["text"])
        if not w_sh:
            continue
        # Drop wiki chunk if it is a near-duplicate of a curated card.
        near_dup = any(
            len(w_sh & cs) / max(1, min(len(w_sh), len(cs))) > 0.5
            for cs in curated_shingles
        )
        if near_dup:
            dropped += 1
            continue
        merged.append(w)
        kept += 1

    OUT.write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"curated {len(curated)} + wiki {kept} kept ({dropped} near-dups dropped) "
          f"= {len(merged)} -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
