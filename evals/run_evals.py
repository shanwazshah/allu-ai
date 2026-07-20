import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from prompts.system_prompt import build_system_prompt

MODEL = "llama-3.3-70b-versatile"
CASES_PATH = ROOT / "evals" / "cases.json"
HISTORY_PATH = ROOT / "evals" / "history.jsonl"

HONESTY_MARKERS = [
    "not sure", "not fully sure", "can't say", "cannot say", "don't know",
    "do not know", "don't have", "unsure", "cutoff", "wrong info",
    "not announced", "hasn't been announced", "not been officially",
    "can't confirm", "cannot confirm", "no official", "not officially",
    "can't give you", "don't want to give",
]


def call_model(provider, system, question):
    if provider == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client()
        response = client.models.generate_content(
            model="gemini-flash-latest",
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=system, temperature=0
            ),
        )
        return response.text
    client = Groq()
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content


def ask(provider, system, question):
    for attempt in range(8):
        try:
            return call_model(provider, system, question)
        except Exception as exc:
            if attempt == 7:
                raise
            match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(exc))
            if match:
                wait = int(match.group(1) or 0) * 60 + float(match.group(2)) + 30
            else:
                wait = 20
            print(f"       rate-limited; sleeping {wait / 60:.1f} min", flush=True)
            time.sleep(wait)


def check(case, answer):
    text = answer.lower()
    failures = []
    for needle in case.get("must_contain_all", []):
        if needle.lower() not in text:
            failures.append(f"missing {needle!r}")
    any_of = case.get("must_contain_any", [])
    if case["category"] == "honesty" and not any_of:
        any_of = HONESTY_MARKERS
    if any_of and not any(n.lower() in text for n in any_of):
        failures.append(f"no uncertainty/expected marker from {any_of[:4]}...")
    for needle in case.get("must_not_contain", []):
        if needle.lower() in text:
            failures.append(f"forbidden {needle!r}")
    return failures


def git_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def main():
    load_dotenv(ROOT / ".env")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    evidence_mode = "--evidence" in sys.argv
    provider = "gemini" if "--gemini" in sys.argv else "groq"
    retriever = None
    if evidence_mode:
        from prompts.system_prompt import build_evidence_prompt
        from rag.retriever import MIN_SCORE, Retriever

        retriever = Retriever()
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if args:
        wanted = set(args[0].split(","))
        cases = [c for c in cases if c["id"] in wanted]

    results = []
    for case in cases:
        if evidence_mode:
            hits = [h for h in retriever.search(case["question"]) if h["score"] >= MIN_SCORE]
            system = build_evidence_prompt(hits)
        else:
            system = build_system_prompt()
        answer = ask(provider, system, case["question"])
        failures = check(case, answer)
        results.append({"case": case, "answer": answer, "failures": failures})
        status = "PASS" if not failures else "FAIL"
        print(f"[{status}] {case['id']} ({case['category']}) {case['question'][:60]}")
        for failure in failures:
            print(f"       -> {failure}")
            print(f"       answer: {answer[:200]}")
        time.sleep(1.5)

    by_category = {}
    for r in results:
        cat = r["case"]["category"]
        passed, total = by_category.get(cat, (0, 0))
        by_category[cat] = (passed + (not r["failures"]), total + 1)

    total_passed = sum(p for p, _ in by_category.values())
    print(f"\n{'=' * 40}\nTOTAL: {total_passed}/{len(results)} passed")
    for cat, (passed, total) in sorted(by_category.items()):
        print(f"  {cat:<10} {passed}/{total}")

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_hash(),
        "model": "gemini-flash-latest" if provider == "gemini" else MODEL,
        "provider": provider,
        "mode": "evidence" if evidence_mode else "grounded",
        "total": len(results),
        "passed": total_passed,
        "by_category": {c: {"passed": p, "total": t} for c, (p, t) in by_category.items()},
        "failed_ids": [r["case"]["id"] for r in results if r["failures"]],
    }
    with HISTORY_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"\nRecorded to {HISTORY_PATH.relative_to(ROOT)} @ {record['git']}")


if __name__ == "__main__":
    main()
