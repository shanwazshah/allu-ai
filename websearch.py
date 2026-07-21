"""Live web-search tool for the agentic layer.

Returns results in the same shape the retriever produces, so web hits flow
through the existing evidence / citation / fact-check pipeline unchanged. Uses
Tavily when TAVILY_API_KEY is set (cleaner, LLM-ready), else DuckDuckGo via the
keyless `ddgs` library. Any failure returns [] — the app degrades to local
answers, never crashes.
"""

import os
from urllib.parse import urlparse

import requests


def _as_hit(text, source, url, rank):
    return {
        "chunk": {"text": text, "source": source, "url": url, "as_of": "live"},
        "score": max(0.0, 1.0 - 0.1 * rank),
        "web": True,
    }


def _domain(url):
    try:
        return urlparse(url).netloc.replace("www.", "") or "web"
    except Exception:
        return "web"


def _tavily(query, max_results):
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        return None
    resp = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": key,
            "query": query,
            "max_results": max_results,
            "topic": "news",
            "search_depth": "basic",
        },
        timeout=20,
    )
    resp.raise_for_status()
    results = resp.json().get("results", [])
    hits = []
    for i, r in enumerate(results[:max_results]):
        content = (r.get("content") or "").strip()
        title = (r.get("title") or _domain(r.get("url", ""))).strip()
        if content:
            hits.append(_as_hit(f"{title}: {content}", _domain(r.get("url", "")),
                                r.get("url", ""), i))
    return hits


def _duckduckgo(query, max_results):
    from ddgs import DDGS

    hits = []
    with DDGS() as ddgs:
        try:
            results = list(ddgs.news(query, max_results=max_results))
        except Exception:
            results = []
        if not results:
            results = list(ddgs.text(query, max_results=max_results))
    for i, r in enumerate(results[:max_results]):
        body = (r.get("body") or r.get("excerpt") or "").strip()
        title = (r.get("title") or "").strip()
        url = r.get("url") or r.get("href") or ""
        date = (r.get("date") or "").strip()
        if not (title or body):
            continue
        prefix = f"[{date}] " if date else ""
        hits.append(_as_hit(f"{prefix}{title}: {body}", _domain(url), url, i))
    return hits


def web_search(query, max_results=4):
    query = query.strip()
    if not query:
        return []
    if "allu arjun" not in query.lower():
        query = f"Allu Arjun {query}"
    try:
        tavily = _tavily(query, max_results)
        if tavily is not None:
            return tavily
        return _duckduckgo(query, max_results)
    except Exception:
        return []
