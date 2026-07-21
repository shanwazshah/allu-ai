import json
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "corpus_wiki.json"
API = "https://en.wikipedia.org/w/api.php"
AS_OF = "2026-07"

PAGES = [
    "Allu Arjun",
    "Allu Arjun filmography",
    "List of awards and nominations received by Allu Arjun",
    "Pushpa: The Rise",
    "Pushpa 2: The Rule",
    "Ala Vaikunthapurramuloo",
    "Arya (2004 film)",
    "Arya 2",
    "Race Gurram",
    "Sarrainodu",
    "Julayi (2012 film)",
    "Duvvada Jagannadham",
    "Rudhramadevi (film)",
    "S/O Satyamurthy",
    "Naa Peru Surya, Naa Illu India",
    "Vedam (film)",
    "Badrinath (film)",
    "Devi Sri Prasad",
    "Allu Aravind",
    "Allu Sirish",
]

SKIP_SECTIONS = {
    "references", "external links", "see also", "notes", "bibliography",
    "further reading", "filmography", "discography", "awards and nominations",
}

CHUNK_CHARS = 900
MIN_CHUNK_CHARS = 120


def fetch_plaintext(title):
    for attempt in range(5):
        response = requests.get(
            API,
            params={
                "action": "query", "prop": "extracts", "explaintext": 1,
                "format": "json", "redirects": 1, "titles": title,
            },
            headers={"User-Agent": "AlluAI-fan-project/1.0 (educational RAG demo)"},
            timeout=30,
        )
        if response.status_code == 429:
            wait = 5 * (attempt + 1)
            print(f"  .. rate-limited on {title}, retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
            continue
        response.raise_for_status()
        pages = response.json()["query"]["pages"]
        page = next(iter(pages.values()))
        return page.get("title", title), page.get("extract", "")
    raise RuntimeError(f"gave up fetching {title} after repeated rate limits")


def split_sections(text):
    sections, current_name, current_lines = [], "Introduction", []
    for line in text.splitlines():
        heading = re.fullmatch(r"=+ (.+?) =+", line.strip())
        if heading:
            sections.append((current_name, "\n".join(current_lines)))
            current_name, current_lines = heading.group(1).strip(), []
        else:
            current_lines.append(line)
    sections.append((current_name, "\n".join(current_lines)))
    return sections


def chunk_section(section_text):
    paragraphs = [p.strip() for p in section_text.split("\n") if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if current and len(current) + len(para) > CHUNK_CHARS:
            chunks.append(current)
            current = para
        else:
            current = f"{current} {para}".strip()
    if current:
        chunks.append(current)
    return [c for c in chunks if len(c) >= MIN_CHUNK_CHARS]


def normalize(text):
    return re.sub(r"\W+", "", text.lower())


def main():
    chunks, seen = [], set()
    for title in PAGES:
        real_title, text = fetch_plaintext(title)
        if not text:
            print(f"  !! empty extract for {title}", file=sys.stderr)
            continue
        count = 0
        for section_name, section_text in split_sections(text):
            if section_name.lower() in SKIP_SECTIONS:
                continue
            for piece in chunk_section(section_text):
                key = normalize(piece)[:400]
                if key in seen:
                    continue
                seen.add(key)
                chunks.append(
                    {
                        "id": f"w{len(chunks) + 1:04d}",
                        "text": f"[{real_title} — {section_name}] {piece}",
                        "source": f"Wikipedia — {real_title}",
                        "url": "https://en.wikipedia.org/wiki/"
                        + real_title.replace(" ", "_"),
                        "as_of": AS_OF,
                    }
                )
                count += 1
        print(f"  {real_title}: {count} chunks")
        time.sleep(2.0)

    OUT_PATH.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"\nwrote {len(chunks)} chunks -> {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
