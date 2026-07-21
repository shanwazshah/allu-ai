import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from rag.chunkers import STRATEGIES, load_pages
from rag.retriever import EMBED_MODEL

OUT = ROOT / "data" / "chunked"


def make_completer():
    """8B completion for proposition chunking, with light rate-limit backoff."""
    from groq import Groq

    client = Groq()

    def complete(prompt):
        for attempt in range(6):
            try:
                r = client.chat.completions.create(
                    model="llama-3.1-8b-instant", temperature=0, max_tokens=700,
                    messages=[{"role": "user", "content": prompt}],
                )
                return r.choices[0].message.content
            except Exception as exc:
                import re
                m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(exc))
                wait = (int(m.group(1) or 0) * 60 + float(m.group(2)) + 5) if m else 20
                print(f"    8b rate-limited, sleeping {wait:.0f}s", flush=True)
                time.sleep(wait)
        return None

    return complete


def main():
    which = sys.argv[1:] or list(STRATEGIES)
    OUT.mkdir(parents=True, exist_ok=True)
    pages = load_pages()
    print(f"{len(pages)} pages loaded\n")

    model = completer = None
    if "semantic" in which:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBED_MODEL)
    if "proposition" in which:
        completer = make_completer()

    for name in which:
        started = time.perf_counter()
        chunks = STRATEGIES[name](pages, model=model, complete=completer)
        (OUT / f"corpus_{name}.json").write_text(
            json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        sizes = [len(c["text"]) for c in chunks]
        avg = sum(sizes) / len(sizes) if sizes else 0
        kinds = {}
        for c in chunks:
            kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
        elapsed = time.perf_counter() - started
        print(f"{name:12} {len(chunks):4} chunks | avg {avg:4.0f} chars | "
              f"{dict(sorted(kinds.items()))} | {elapsed:.1f}s")


if __name__ == "__main__":
    main()
