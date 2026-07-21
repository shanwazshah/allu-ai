"""Gather a multi-format Allu Arjun dataset from Wikipedia.

Unlike ingest.py (which flattens everything to clean prose), this preserves the
DIFFERENT data shapes that make real-world chunking hard: narrative prose,
key-value infoboxes, and structured tables (filmography, awards, box office).
Output: one JSON per page under data/dataset/, plus a manifest summarising the
format variety captured.
"""

import json
import re
import sys
import time
from html.parser import HTMLParser
from html import unescape
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "dataset"
API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "AlluAI-fan-project/1.0 (educational RAG dataset)"}
AS_OF = "2026-07"

PAGES = [
    "Allu Arjun",
    "Allu Arjun filmography",
    "List of awards and nominations received by Allu Arjun",
    "Gangotri (2003 film)",
    "Arya (2004 film)",
    "Bunny (2005 film)",
    "Desamuduru",
    "Parugu",
    "Arya 2",
    "Vedam (film)",
    "Badrinath (film)",
    "Julayi",
    "Iddarammayilatho",
    "Race Gurram",
    "S/O Satyamurthy",
    "Rudhramadevi (film)",
    "Sarrainodu",
    "Duvvada Jagannadham",
    "Naa Peru Surya, Naa Illu India",
    "Ala Vaikunthapurramuloo",
    "Pushpa: The Rise",
    "Pushpa 2: The Rule",
    "Allu Aravind",
    "Allu Sirish",
    "Devi Sri Prasad",
]

SKIP_SECTIONS = {
    "references", "external links", "see also", "notes", "bibliography",
    "further reading", "citations", "footnotes",
}


def api_get(params):
    for attempt in range(5):
        r = requests.get(API, params=params, headers=HEADERS, timeout=40)
        if r.status_code == 429:
            wait = 5 * (attempt + 1)
            print(f"    .. 429, retry in {wait}s", file=sys.stderr)
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("repeated rate limits")


def get_prose_sections(title):
    data = api_get({
        "action": "query", "prop": "extracts", "explaintext": 1,
        "format": "json", "redirects": 1, "titles": title,
    })
    page = next(iter(data["query"]["pages"].values()))
    text = page.get("extract", "")
    real_title = page.get("title", title)
    sections, name, buf = [], "Introduction", []
    for line in text.splitlines():
        h = re.fullmatch(r"(=+)\s*(.+?)\s*=+", line.strip())
        if h and len(h.group(1)) >= 2:
            if buf:
                sections.append((name, "\n".join(buf).strip()))
            name, buf = h.group(2), []
        else:
            buf.append(line)
    if buf:
        sections.append((name, "\n".join(buf).strip()))
    return real_title, [
        {"section": n, "text": t}
        for n, t in sections
        if t and n.lower() not in SKIP_SECTIONS
    ]


class TableHTMLParser(HTMLParser):
    """Extract <table> elements as row-lists, flagging infoboxes."""

    def __init__(self):
        super().__init__()
        self.tables = []
        self._depth = 0
        self._cur = None
        self._row = None
        self._cell = None
        self._is_infobox = False
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        cls = dict(attrs).get("class", "")
        if tag in ("style", "script"):
            self._skip += 1
            return
        if tag == "table":
            self._depth += 1
            if self._depth == 1:
                self._cur = []
                self._is_infobox = "infobox" in cls
        elif tag == "tr" and self._cur is not None and self._depth == 1:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = {"tag": tag, "text": ""}

    def handle_data(self, data):
        if self._skip == 0 and self._cell is not None:
            self._cell["text"] += data

    def handle_endtag(self, tag):
        if tag in ("style", "script"):
            self._skip = max(0, self._skip - 1)
            return
        if tag in ("td", "th") and self._cell is not None:
            self._row.append(self._cell)
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self._cur.append(self._row)
            self._row = None
        elif tag == "table":
            if self._depth == 1 and self._cur is not None:
                self.tables.append({"is_infobox": self._is_infobox, "rows": self._cur})
                self._cur = None
            self._depth = max(0, self._depth - 1)


def clean(text):
    text = unescape(text)
    text = re.sub(r"\[\d+\]", "", text)          # drop [1] ref markers
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_structured(title):
    data = api_get({
        "action": "parse", "prop": "text", "format": "json",
        "redirects": 1, "page": title,
    })
    html = data["parse"]["text"]["*"]
    parser = TableHTMLParser()
    parser.feed(html)

    infobox, tables = {}, []
    for tbl in parser.tables:
        if tbl["is_infobox"]:
            for row in tbl["rows"]:
                cells = [clean(c["text"]) for c in row]
                if len(row) == 2 and row[0]["tag"] == "th" and cells[0] and cells[1]:
                    infobox[cells[0]] = cells[1]
        else:
            rows = [[clean(c["text"]) for c in r] for r in tbl["rows"]]
            rows = [r for r in rows if any(r)]
            if len(rows) >= 3 and len(rows[0]) >= 2:   # real data tables only
                tables.append({"headers": rows[0], "rows": rows[1:]})
    return infobox, tables


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for title in PAGES:
        try:
            real_title, sections = get_prose_sections(title)
            time.sleep(1.5)
            infobox, tables = get_structured(title)
            time.sleep(1.5)
        except Exception as exc:
            print(f"  !! {title}: {exc}", file=sys.stderr)
            continue
        record = {
            "title": real_title,
            "url": "https://en.wikipedia.org/wiki/" + real_title.replace(" ", "_"),
            "as_of": AS_OF,
            "infobox": infobox,
            "sections": sections,
            "tables": tables,
        }
        slug = re.sub(r"\W+", "_", real_title).strip("_")
        (OUT / f"{slug}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        table_rows = sum(len(t["rows"]) for t in tables)
        manifest.append({
            "title": real_title, "infobox_fields": len(infobox),
            "sections": len(sections), "tables": len(tables), "table_rows": table_rows,
        })
        print(f"  {real_title}: infobox={len(infobox)} fields | "
              f"{len(sections)} sections | {len(tables)} tables ({table_rows} rows)")

    (OUT / "_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    tot_ib = sum(m["infobox_fields"] for m in manifest)
    tot_sec = sum(m["sections"] for m in manifest)
    tot_tbl = sum(m["tables"] for m in manifest)
    tot_rows = sum(m["table_rows"] for m in manifest)
    print(f"\n{len(manifest)} pages -> {OUT.relative_to(ROOT)}")
    print(f"TOTAL: {tot_ib} infobox fields | {tot_sec} prose sections | "
          f"{tot_tbl} tables | {tot_rows} table rows")


if __name__ == "__main__":
    main()
