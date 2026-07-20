import os
import traceback

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from groq import Groq
from openai import OpenAI

from prompts.system_prompt import build_evidence_prompt, build_system_prompt
from rag.retriever import Retriever

load_dotenv()

MODEL = "llama-3.3-70b-versatile"
AUX_MODEL = "llama-3.1-8b-instant"
GEMINI_MODEL = "gemini-flash-latest"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

OPENAI_COMPAT = {
    "openrouter": (
        "https://openrouter.ai/api/v1",
        os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"),
    ),
    "mistral": ("https://api.mistral.ai/v1", "mistral-small-latest"),
}

build_system_prompt = st.cache_data(build_system_prompt)
get_retriever = st.cache_resource(Retriever)

SUGGESTIONS = [
    ("🎬 His best movies", "What are Allu Arjun's best movies of all time?"),
    ("🏆 National Award story", "Tell me the story of Allu Arjun's National Award win."),
    ("🕺 Famous dance steps", "What are Allu Arjun's most famous dance steps?"),
    ("🔥 The Pushpa phenomenon", "Why did Pushpa become such a massive phenomenon?"),
    ("👶 Early life & family", "Tell me about Allu Arjun's early life and film family."),
    ("💥 Best mass moments", "What are Allu Arjun's best mass moments on screen?"),
]

st.set_page_config(page_title="Allu AI", page_icon="🔥", layout="centered")

st.title("Allu AI 🔥 — Everything About the Stylish Star")
st.caption("Ask me anything about Allu Arjun — movies, awards, dance, mass moments!")

with st.sidebar:
    st.header("About")
    st.write("A fan-made AI project. Not affiliated with Allu Arjun.")
    evidence_mode = st.toggle(
        "🔎 Evidence Mode",
        value=True,
        help="Answers only from verified, cited sources — honest abstention otherwise.",
    )
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

def load_api_keys():
    keys = [k.strip() for k in os.getenv("GROQ_API_KEYS", "").split(",") if k.strip()]
    single = os.getenv("GROQ_API_KEY", "").strip()
    if single and single not in keys:
        keys.append(single)
    return keys

def stream_gemini(system, history):
    client = genai.Client(api_key=GEMINI_API_KEY)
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
        yield from stream_gemini(system, history)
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


def aux_complete(prompt_text, max_tokens=200):
    for label, kind, key in PROVIDERS:
        if kind != "groq":
            continue
        try:
            response = Groq(api_key=key).chat.completions.create(
                model=AUX_MODEL,
                temperature=0,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt_text}],
            )
            return response.choices[0].message.content.strip()
        except Exception:
            traceback.print_exc()
    return None


def rewrite_query(prior_messages, question):
    if not prior_messages:
        return question
    convo = "\n".join(
        f"{m['role']}: {m['content'][:300]}" for m in prior_messages[-6:]
    )
    rewritten = aux_complete(
        "Conversation so far:\n"
        f"{convo}\n\n"
        f"Latest question: {question}\n\n"
        "Rewrite the latest question as ONE standalone search query about the "
        "actor Allu Arjun, resolving pronouns and references from the "
        "conversation. Reply with only the query, nothing else."
    )
    if not rewritten or len(rewritten) > 300:
        return question
    return rewritten


def verify_citations(hits, answer):
    evidence = "\n".join(
        f"[{n}] {h['chunk']['text']}" for n, h in enumerate(hits, 1)
    )
    report = aux_complete(
        "You are a careful fact-checker.\n\n"
        f"EVIDENCE:\n{evidence}\n\n"
        f"ANSWER:\n{answer}\n\n"
        "Go claim by claim. For each factual claim in the ANSWER (names, "
        "dates, numbers, titles, events — ignore tone and opinions), quote "
        "the evidence passage that states it, or write NO MATCH if none "
        "does. A claim counts as supported if any single passage states it, "
        "even in different words.\n"
        "Then on the FINAL line write exactly:\n"
        "VERDICT: SUPPORTED\n"
        "or\n"
        "VERDICT: UNSUPPORTED - <quote each NO MATCH claim's text, "
        "comma-separated; never refer to claims by number>",
        max_tokens=500,
    )
    if not report:
        return None
    for line in reversed(report.splitlines()):
        stripped = line.strip()
        if stripped.upper().startswith("VERDICT:"):
            verdict = stripped[8:].strip()
            return verdict.upper() if verdict.upper() == "SUPPORTED" else verdict
    if "NO MATCH" in report:
        return "UNSUPPORTED - checker flagged claims without evidence backing"
    if "SUPPORTED" in report.upper():
        return "SUPPORTED"
    print(f"unparseable fact-check report: {report[:300]}", flush=True)
    return None


PROVIDERS = [("Groq", "groq", k) for k in load_api_keys()]
if os.getenv("OPENROUTER_API_KEY", "").strip():
    PROVIDERS.append(("OpenRouter", "openrouter", os.getenv("OPENROUTER_API_KEY").strip()))
if os.getenv("MISTRAL_API_KEY", "").strip():
    PROVIDERS.append(("Mistral", "mistral", os.getenv("MISTRAL_API_KEY").strip()))
if GEMINI_API_KEY:
    PROVIDERS.append(("Gemini", "gemini", GEMINI_API_KEY))
PROVIDERS.extend(("Groq 8B", "groq-8b", k) for k in load_api_keys())

if not PROVIDERS:
    st.error(
        "No API keys found, machaa! Copy `.env.example` to `.env` and add at "
        "least a GROQ_API_KEY (CEREBRAS_API_KEY and GEMINI_API_KEY also work)."
    )
    st.stop()

if "provider_index" not in st.session_state:
    st.session_state.provider_index = 0

prompt = None
for col, (label, question) in zip(st.columns(3) + st.columns(3), SUGGESTIONS):
    if col.button(label, use_container_width=True):
        prompt = question

def show_evidence(hits, search_query=None):
    with st.expander("📚 Evidence"):
        if search_query:
            st.caption(f"Searched: {search_query}")
        for n, hit in enumerate(hits, 1):
            chunk = hit["chunk"]
            st.markdown(
                f"**[{n}]** {chunk['text']}\n\n"
                f"— [{chunk['source']}]({chunk['url']}), "
                f"as of {chunk['as_of']} · relevance {hit['score']:.2f}"
            )


def show_verdict(verdict):
    if not verdict:
        return
    if verdict.startswith("SUPPORTED"):
        st.caption("✅ Fact-check: every claim is backed by the cited evidence.")
    else:
        st.caption(f"⚠️ Fact-check: {verdict[:200]}")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("evidence"):
            show_verdict(message.get("verdict"))
            show_evidence(message["evidence"], message.get("query"))

typed = st.chat_input("Ask about Allu Arjun...")
if typed:
    prompt = typed

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            hits = []
            search_query = prompt
            if evidence_mode:
                with st.spinner("Checking the evidence..."):
                    search_query = rewrite_query(
                        st.session_state.messages[:-1], prompt
                    )
                    hits = get_retriever().search(search_query)
                system = build_evidence_prompt(hits)
            else:
                system = build_system_prompt()
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages
            ]
            messages = [{"role": "system", "content": system}] + history

            reply = None
            answered_by = None
            errors = []
            start = st.session_state.provider_index % len(PROVIDERS)
            for offset in range(len(PROVIDERS)):
                idx = (start + offset) % len(PROVIDERS)
                label, kind, key = PROVIDERS[idx]
                try:
                    reply = st.write_stream(
                        stream_provider(kind, key, system, messages, history)
                    )
                    st.session_state.provider_index = idx
                    answered_by = label
                    break
                except Exception as exc:
                    errors.append((label, exc))
                    traceback.print_exc()
        except Exception:
            traceback.print_exc()
            st.session_state.messages.pop()
            st.error("Something broke on our side, machaa. Try again!")
        else:
            if reply is None:
                st.session_state.messages.pop()
                detail = " · ".join(
                    f"{label}: {type(exc).__name__}" for label, exc in errors
                )
                st.warning(
                    "Every configured provider is tapped out or unreachable "
                    f"right now, machaa ({detail}). Wait a few minutes and "
                    "ask again!"
                )
            else:
                if answered_by != "Groq":
                    st.caption(f"⚡ Answered via {answered_by} fallback.")
                verdict = None
                if hits:
                    with st.spinner("Fact-checking against the evidence..."):
                        verdict = verify_citations(hits, reply)
                    show_verdict(verdict)
                    show_evidence(hits, search_query)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": reply,
                        "evidence": hits,
                        "query": search_query,
                        "verdict": verdict,
                    }
                )
