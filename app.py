import os
import traceback

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from groq import AuthenticationError, Groq, RateLimitError

from prompts.system_prompt import build_evidence_prompt, build_system_prompt
from rag.retriever import MIN_SCORE, Retriever

load_dotenv()

MODEL = "llama-3.3-70b-versatile"
GEMINI_MODEL = "gemini-flash-latest"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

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


API_KEYS = load_api_keys()
if not API_KEYS:
    st.error(
        "GROQ_API_KEY is missing, machaa! Copy `.env.example` to `.env`, "
        "add your Groq API key, and restart the app."
    )
    st.stop()

if "key_index" not in st.session_state:
    st.session_state.key_index = 0

prompt = None
for col, (label, question) in zip(st.columns(3) + st.columns(3), SUGGESTIONS):
    if col.button(label, use_container_width=True):
        prompt = question

def show_evidence(hits):
    with st.expander("📚 Evidence"):
        for n, hit in enumerate(hits, 1):
            chunk = hit["chunk"]
            st.markdown(
                f"**[{n}]** {chunk['text']}\n\n"
                f"— [{chunk['source']}]({chunk['url']}), "
                f"as of {chunk['as_of']} · relevance {hit['score']:.2f}"
            )


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("evidence"):
            show_evidence(message["evidence"])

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
            if evidence_mode:
                with st.spinner("Checking the evidence..."):
                    hits = [
                        h for h in get_retriever().search(prompt) if h["score"] >= MIN_SCORE
                    ]
                system = build_evidence_prompt(hits)
            else:
                system = build_system_prompt()
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages
            ]
            messages = [{"role": "system", "content": system}] + history

            reply = None
            last_key_error = None
            for offset in range(len(API_KEYS)):
                idx = (st.session_state.key_index + offset) % len(API_KEYS)
                client = Groq(api_key=API_KEYS[idx])
                try:
                    stream = client.chat.completions.create(
                        model=MODEL, messages=messages, stream=True
                    )
                    reply = st.write_stream(
                        chunk.choices[0].delta.content or "" for chunk in stream
                    )
                    st.session_state.key_index = idx
                    break
                except (RateLimitError, AuthenticationError) as e:
                    last_key_error = e
                    continue

            if reply is None and GEMINI_API_KEY:
                try:
                    reply = st.write_stream(stream_gemini(system, history))
                    st.caption("⚡ Groq quota was tapped out — answered via Gemini.")
                except Exception:
                    traceback.print_exc()
            if reply is None:
                raise last_key_error
        except RateLimitError:
            st.session_state.messages.pop()
            st.warning(
                "Every configured Groq key (and Gemini, if set up) is "
                "tapped out right now, machaa — they're all fine, just "
                "tapped out! Wait a few minutes and ask again."
            )
        except AuthenticationError:
            st.session_state.messages.pop()
            st.error(
                "Groq rejected every configured API key. Check the "
                "GROQ_API_KEY / GROQ_API_KEYS value in your .env file and "
                "restart the app."
            )
        except Exception:
            st.session_state.messages.pop()
            st.error(
                "Couldn't reach the AI provider, machaa. Check your "
                "internet connection and try again!"
            )
        else:
            if hits:
                show_evidence(hits)
            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "evidence": hits}
            )
