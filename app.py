import html
import os
import traceback

import streamlit as st
from dotenv import load_dotenv

load_dotenv()  # local .env; on Hugging Face Spaces, secrets are already env vars

from core.pipeline import RAGPipeline

# The UI is a thin adapter over the shared core: identical retrieval,
# guardrails, caching and agent behaviour to the FastAPI service.
get_pipeline = st.cache_resource(RAGPipeline)

SUGGESTIONS = [
    ("His best movies", "What are Allu Arjun's best movies of all time?"),
    ("The National Award", "Tell me the story of Allu Arjun's National Award win."),
    ("Why Pushpa exploded", "Why did Pushpa become such a massive phenomenon?"),
    ("Latest news", "What is the latest news about Allu Arjun?"),
]

# st.chat_message accepts an emoji, an image URL or a path.
ASSISTANT_AVATAR = "🔥"
USER_AVATAR = "🙂"

st.set_page_config(page_title="Allu AI", page_icon="🔥", layout="centered")

# Skipped when .env already supplied the keys, because merely reading
# st.secrets with no secrets.toml makes Streamlit render a warning in the UI.
if not os.getenv("GROQ_API_KEY"):
    try:
        for _k, _v in st.secrets.items():
            os.environ.setdefault(_k, str(_v))
    except Exception:
        pass

if "messages" not in st.session_state:
    st.session_state.messages = []

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Caveat:wght@600&display=swap');

    :root {
      --bg:      #100D0C;
      --surface: #1A1614;
      --line:    rgba(255, 255, 255, 0.07);
      --accent:  #FF6A2B;
      --text:    #F0EBE7;
      --muted:   #9A8E87;
    }

    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

    .stApp { background: var(--bg); }

    html, body, [class*="css"], .stMarkdown, textarea, input, button {
      font-family: 'Outfit', system-ui, sans-serif;
    }

    .block-container { padding-top: 3.2rem; padding-bottom: 2.5rem; max-width: 720px; }

    @keyframes fade { from { opacity: 0; transform: translateY(10px); }
                      to   { opacity: 1; transform: none; } }

    /* ---------- greeting ---------- */
    .greet { text-align: center; margin-bottom: 34px; animation: fade .5s ease-out; }

    .greet h1 {
      font-size: clamp(2rem, 6vw, 2.7rem);
      font-weight: 600; letter-spacing: -0.02em; line-height: 1.15;
      color: var(--text); margin: 0;
    }
    .greet h1 em {
      font-style: normal;
      background: linear-gradient(95deg, #FF8A3D, #FF4D14);
      -webkit-background-clip: text; background-clip: text;
      -webkit-text-fill-color: transparent;
    }
    .greet p {
      margin: 12px auto 0; max-width: 420px;
      color: var(--muted); font-size: 1rem; font-weight: 300; line-height: 1.6;
    }

    /* ---------- suggestion pills ---------- */
    .stButton > button {
      width: 100%;
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 0.7rem 1rem;
      font-size: 0.9rem; font-weight: 400;
      text-align: left;
      transition: background .15s ease, border-color .15s ease, transform .15s ease;
      box-shadow: none;
    }
    .stButton > button:hover {
      background: #221C19;
      border-color: rgba(255, 106, 43, 0.45);
      transform: translateY(-1px);
    }
    .stButton > button:active { transform: none; }

    /* ---------- chat ---------- */
    .who { display: none; }

    [data-testid="stChatMessage"] {
      background: transparent;
      border: none;
      padding: 0.4rem 0;
      margin-bottom: 0.5rem;
      animation: fade .3s ease-out;
    }
    [data-testid="stChatMessage"]:has(.who-user) [data-testid="stChatMessageContent"] {
      background: var(--surface);
      border-radius: 14px;
      padding: 0.85rem 1.05rem;
    }
    [data-testid="stChatMessage"] p {
      line-height: 1.75; color: var(--text); font-weight: 300; font-size: 1rem;
    }
    [data-testid="stChatMessage"] strong { color: #fff; font-weight: 600; }

    [data-testid="stChatInput"] {
      border: 1px solid var(--line) !important;
      border-radius: 14px !important;
      background: var(--surface) !important;
      box-shadow: none;
    }
    [data-testid="stChatInput"]:focus-within {
      border-color: rgba(255, 106, 43, 0.55) !important;
    }
    [data-testid="stChatInput"] textarea {
      font-size: 1rem; font-weight: 300; color: var(--text) !important;
    }

    /* ---------- sources ---------- */
    .srcs { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
    .src {
      font-size: 0.74rem; font-weight: 300;
      padding: 3px 10px; border-radius: 8px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid var(--line);
      color: var(--muted); text-decoration: none;
      transition: color .15s ease, border-color .15s ease;
    }
    .src:hover { color: var(--accent); border-color: rgba(255, 106, 43, 0.4); }

    /* ---------- sidebar ---------- */
    section[data-testid="stSidebar"] {
      background: #0C0A09;
      border-right: 1px solid var(--line);
    }
    section[data-testid="stSidebar"] .block-container { padding-top: 2rem; }

    .brand {
      font-size: 1.15rem; font-weight: 600; letter-spacing: -0.01em;
      color: var(--text); margin-bottom: 2px;
    }
    .brand span { color: var(--accent); }
    .brand-sub {
      font-size: 0.78rem; font-weight: 300; color: var(--muted); margin-bottom: 22px;
    }

    .sign {
      margin-top: 26px; padding-top: 18px; border-top: 1px solid var(--line);
      text-align: center;
    }
    .sign .name {
      font-family: 'Caveat', cursive; font-size: 1.55rem; color: var(--accent);
      line-height: 1.1;
    }
    .sign .note {
      margin-top: 8px; font-size: 0.68rem; font-weight: 300;
      color: var(--muted); line-height: 1.5;
    }

    section[data-testid="stSidebar"] .stButton > button {
      text-align: center; font-size: 0.85rem;
    }

    [data-testid="stSpinner"] > div { border-top-color: var(--accent) !important; }
    [data-testid="stCaptionContainer"] p {
      font-size: 0.76rem !important; color: var(--muted) !important;
    }

    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(255,255,255,.1); border-radius: 999px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(255,106,43,.4); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(
        '<div class="brand">Allu <span>AI</span></div>'
        '<div class="brand-sub">Everything about the Icon Star</div>',
        unsafe_allow_html=True,
    )
    evidence_mode = st.toggle(
        "Evidence mode",
        value=True,
        help="Answers only from verified, cited sources — says so honestly when unsure.",
    )
    if st.button("New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown(
        '<div class="sign"><div class="name">Allu Arjun</div>'
        '<div class="note">A fan project · not affiliated<br>Thaggedhe Le 🔥</div></div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- greeting
greet_slot = st.empty()
chips_slot = st.empty()

if not st.session_state.messages:
    greet_slot.markdown(
        """
        <div class="greet">
          <h1>Ask me anything about <em>Allu Arjun</em></h1>
          <p>Movies, awards, dance, mass moments — answered from real sources,
             with the latest news when you need it.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

if not get_pipeline().router.providers:
    st.error(
        "No API keys found! Copy `.env.example` to `.env` and add at least a "
        "GROQ_API_KEY (OpenRouter, Mistral, and Gemini keys also work)."
    )
    st.stop()

prompt = None
if not st.session_state.messages:
    with chips_slot.container():
        row1, row2 = st.columns(2), st.columns(2)
        for col, (label, question) in zip(row1 + row2, SUGGESTIONS):
            if col.button(label, use_container_width=True, key=f"s_{label}"):
                prompt = question


def show_sources(hits):
    seen, chips = set(), []
    for hit in hits:
        chunk = hit["chunk"]
        if chunk["source"] in seen:
            continue
        seen.add(chunk["source"])
        name = html.escape(chunk["source"].replace("Wikipedia — ", ""))
        url = html.escape(chunk["url"], quote=True)
        chips.append(
            f'<a class="src" href="{url}" target="_blank" rel="noopener">{name}</a>'
        )
    if chips:
        st.markdown('<div class="srcs">' + "".join(chips) + "</div>",
                    unsafe_allow_html=True)


def role_marker(role):
    """Stable hook for per-role styling (see .who-* in the CSS)."""
    return f'<span class="who who-{"ai" if role == "assistant" else "user"}"></span>'


for message in st.session_state.messages:
    avatar = ASSISTANT_AVATAR if message["role"] == "assistant" else USER_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(role_marker(message["role"]) + message["content"],
                    unsafe_allow_html=True)
        if message.get("evidence"):
            show_sources(message["evidence"])

typed = st.chat_input("Ask about Allu Arjun…")
if typed:
    prompt = typed

if prompt:
    # First question: clear the greeting and the suggestions right away.
    if not st.session_state.messages:
        greet_slot.empty()
        chips_slot.empty()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(role_marker("user") + prompt, unsafe_allow_html=True)
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        st.markdown(role_marker("assistant"), unsafe_allow_html=True)
        pipeline = get_pipeline()
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]
        try:
            with st.spinner("Looking it up…"):
                ctx = pipeline.prepare(prompt, history, evidence_mode)
            if ctx.used_web:
                st.caption("Searched the web for the latest")
            reply = st.write_stream(pipeline.stream(ctx))
            result = pipeline.finalize(ctx, reply)
        except Exception:
            traceback.print_exc()
            st.session_state.messages.pop()
            st.error("Something broke on our side. Try again!")
        else:
            if not result.answer:
                st.session_state.messages.pop()
                st.warning("All engines are busy right now. Try again in a minute.")
            else:
                if result.sources:
                    show_sources(result.sources)
                st.session_state.messages.append(
                    {"role": "assistant", "content": result.answer,
                     "evidence": result.sources}
                )
