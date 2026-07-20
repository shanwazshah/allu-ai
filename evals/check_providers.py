import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")


def ping(label, fn):
    try:
        out = fn()
        print(f"[OK]   {label:24} -> {out[:40]!r}")
    except Exception as exc:
        msg = str(exc)
        kind = "quota/rate-limit" if "429" in msg or "rate limit" in msg.lower() else \
               "payment required" if "402" in msg else type(exc).__name__
        print(f"[FAIL] {label:24} -> {kind}: {msg[:110]}")


def groq(model):
    from groq import Groq

    r = Groq().chat.completions.create(
        model=model, max_tokens=5, messages=[{"role": "user", "content": "say ok"}]
    )
    return r.choices[0].message.content or ""


def cerebras():
    from openai import OpenAI

    client = OpenAI(
        api_key=os.getenv("CEREBRAS_API_KEY"), base_url="https://api.cerebras.ai/v1"
    )
    r = client.chat.completions.create(
        model="gpt-oss-120b", max_tokens=5,
        messages=[{"role": "user", "content": "say ok"}],
    )
    return r.choices[0].message.content or ""


def gemini():
    from google import genai

    client = genai.Client()
    r = client.models.generate_content(model="gemini-flash-latest", contents="say ok")
    return r.text or ""


ping("Groq llama-3.3-70b", lambda: groq("llama-3.3-70b-versatile"))
ping("Groq llama-3.1-8b", lambda: groq("llama-3.1-8b-instant"))
if os.getenv("CEREBRAS_API_KEY"):
    ping("Cerebras gpt-oss-120b", cerebras)
if os.getenv("GEMINI_API_KEY"):
    ping("Gemini flash-latest", gemini)
