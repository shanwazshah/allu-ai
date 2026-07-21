import os
import sys
from pathlib import Path

from dotenv import load_dotenv

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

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


def openai_compat(env_key, base_url, model):
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv(env_key), base_url=base_url)
    r = client.chat.completions.create(
        model=model, max_tokens=5,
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
if os.getenv("OPENROUTER_API_KEY"):
    ping("OpenRouter", lambda: openai_compat(
        "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1",
        os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")))
if os.getenv("MISTRAL_API_KEY"):
    ping("Mistral small", lambda: openai_compat(
        "MISTRAL_API_KEY", "https://api.mistral.ai/v1", "mistral-small-latest"))
if os.getenv("GEMINI_API_KEY"):
    ping("Gemini flash-latest", gemini)
