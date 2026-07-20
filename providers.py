import os
import re
import threading
import time

from dotenv import load_dotenv

load_dotenv()

from google import genai
from google.genai import types as genai_types
from groq import Groq
from openai import OpenAI

MODEL = "llama-3.3-70b-versatile"
AUX_MODEL = "llama-3.1-8b-instant"
GEMINI_MODEL = "gemini-flash-latest"

OPENAI_COMPAT = {
    "openrouter": (
        "https://openrouter.ai/api/v1",
        os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"),
    ),
    "mistral": ("https://api.mistral.ai/v1", "mistral-small-latest"),
}

QUOTA_PATTERN = re.compile(r"try again in (?:(\d+)m)?([\d.]+)s", re.IGNORECASE)


def load_api_keys():
    keys = [k.strip() for k in os.getenv("GROQ_API_KEYS", "").split(",") if k.strip()]
    single = os.getenv("GROQ_API_KEY", "").strip()
    if single and single not in keys:
        keys.append(single)
    return keys


def build_providers():
    groq_keys = load_api_keys()
    many = len(groq_keys) > 1
    providers = [
        (f"Groq #{i + 1}" if many else "Groq", "groq", k)
        for i, k in enumerate(groq_keys)
    ]
    if os.getenv("OPENROUTER_API_KEY", "").strip():
        providers.append(
            ("OpenRouter", "openrouter", os.getenv("OPENROUTER_API_KEY").strip())
        )
    if os.getenv("MISTRAL_API_KEY", "").strip():
        providers.append(("Mistral", "mistral", os.getenv("MISTRAL_API_KEY").strip()))
    if os.getenv("GEMINI_API_KEY", "").strip():
        providers.append(("Gemini", "gemini", os.getenv("GEMINI_API_KEY").strip()))
    providers.extend(
        (f"Groq 8B #{i + 1}" if many else "Groq 8B", "groq-8b", k)
        for i, k in enumerate(groq_keys)
    )
    return providers


def stream_gemini(key, system, history):
    client = genai.Client(api_key=key)
    contents = [
        genai_types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[genai_types.Part(text=m["content"])],
        )
        for m in history
    ]
    for chunk in client.models.generate_content_stream(
        model=GEMINI_MODEL,
        contents=contents,
        config=genai_types.GenerateContentConfig(system_instruction=system),
    ):
        yield chunk.text or ""


def stream_provider(kind, key, system, messages, history):
    if kind == "gemini":
        yield from stream_gemini(key, system, history)
        return
    if kind == "groq":
        client, model = Groq(api_key=key), MODEL
    elif kind == "groq-8b":
        client, model = Groq(api_key=key), AUX_MODEL
    else:
        base_url, model = OPENAI_COMPAT[kind]
        client = OpenAI(api_key=key, base_url=base_url)
    for chunk in client.chat.completions.create(model=model, messages=messages, stream=True):
        yield chunk.choices[0].delta.content or ""


def classify_error(exc):
    text = f"{type(exc).__name__}: {exc}"
    lowered = text.lower()
    if (
        "429" in text
        or "rate limit" in lowered
        or "resource_exhausted" in lowered
        or type(exc).__name__ == "RateLimitError"
    ):
        match = QUOTA_PATTERN.search(text)
        if match:
            wait = int(match.group(1) or 0) * 60 + float(match.group(2)) + 10
        else:
            wait = 900
        return "quota", wait
    if "503" in text or "unavailable" in lowered or "overloaded" in lowered:
        return "overload", 60
    if (
        "401" in text
        or "403" in text
        or "invalid api key" in lowered
        or type(exc).__name__ == "AuthenticationError"
    ):
        return "auth", None
    return "error", 30


class ProviderRouter:
    def __init__(self, providers):
        self.providers = providers
        self._state = {}
        self._lock = threading.Lock()

    def available(self):
        now = time.time()
        with self._lock:
            return [
                p
                for p in self.providers
                if not (s := self._state.get(p[0]))
                or (not s["dead"] and s["until"] <= now)
            ]

    def report_success(self, label):
        with self._lock:
            self._state.pop(label, None)

    def report_failure(self, label, exc):
        kind, wait = classify_error(exc)
        with self._lock:
            if kind == "auth":
                self._state[label] = {"dead": True, "until": 0, "why": "bad key"}
            else:
                self._state[label] = {
                    "dead": False,
                    "until": time.time() + wait,
                    "why": kind,
                }
        return kind

    def status(self):
        now = time.time()
        with self._lock:
            rows = []
            for label, _, _ in self.providers:
                s = self._state.get(label)
                if s and s["dead"]:
                    rows.append((label, "dead", 0, s["why"]))
                elif s and s["until"] > now:
                    rows.append((label, "cooling", int(s["until"] - now), s["why"]))
                else:
                    rows.append((label, "ready", 0, ""))
            return rows
