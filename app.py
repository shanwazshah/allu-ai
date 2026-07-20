import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from prompts.system_prompt import SYSTEM_PROMPT

load_dotenv()

MODEL = "llama-3.3-70b-versatile"
FACTS_PATH = Path(__file__).parent / "data" / "facts.json"


@st.cache_data
def build_system_prompt():
    facts = json.loads(FACTS_PATH.read_text(encoding="utf-8"))
    lines = [
        f"\n## Verified facts (as of {facts['as_of']} — prefer these over your own memory)"
    ]
    for category, items in facts["categories"].items():
        lines.append(f"\n### {category}")
        lines.extend(f"- {item}" for item in items)
    return SYSTEM_PROMPT + "\n".join(lines)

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
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    st.error(
        "GROQ_API_KEY is missing, machaa! Copy `.env.example` to `.env`, "
        "add your Groq API key, and restart the app."
    )
    st.stop()

client = Groq(api_key=api_key)

prompt = None
for col, (label, question) in zip(st.columns(3) + st.columns(3), SUGGESTIONS):
    if col.button(label, use_container_width=True):
        prompt = question

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

typed = st.chat_input("Ask about Allu Arjun...")
if typed:
    prompt = typed

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        try:
            stream = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": build_system_prompt()}]
                + st.session_state.messages,
                stream=True,
            )
            reply = st.write_stream(
                chunk.choices[0].delta.content or "" for chunk in stream
            )
        except Exception:
            st.session_state.messages.pop()
            st.error(
                "Couldn't reach the Groq API, machaa. Check your API key and "
                "internet connection, then try again!"
            )
        else:
            st.session_state.messages.append({"role": "assistant", "content": reply})
