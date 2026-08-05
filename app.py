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
    ("The National Award story", "Tell me the story of Allu Arjun's National Award win."),
    ("Why Pushpa exploded", "Why did Pushpa become such a massive phenomenon?"),
    ("What's happening now", "What is the latest news about Allu Arjun?"),
]

# st.chat_message accepts an emoji, an image URL or a path.
ASSISTANT_AVATAR = "✳️"
USER_AVATAR = "🙂"

st.set_page_config(page_title="Allu AI", page_icon="✳️", layout="centered")

# Skipped when .env already supplied the keys, because merely reading st.secrets
# with no secrets.toml makes Streamlit render a warning in the UI.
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
    @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@300;400;450;500;600&display=swap');

    :root {
      --bg:        #262624;   /* warm charcoal, not blue-black */
      --bg-side:   #1F1E1D;
      --raised:    #302F2C;
      --line:      #3B3A36;
      --text:      #EDEBE8;
      --text-dim:  #A6A29B;
      --accent:    #D97757;   /* one warm accent, used sparingly */
    }

    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

    .stApp { background: var(--bg); }

    html, body, [class*="css"], .stMarkdown, textarea, input, button {
      font-family: 'Inter', system-ui, -apple-system, sans-serif;
      -webkit-font-smoothing: antialiased;
    }

    .block-container {
      padding-top: 4.5rem; padding-bottom: 2rem; max-width: 720px;
    }

    @keyframes fade { from { opacity: 0; transform: translateY(6px); }
                      to   { opacity: 1; transform: none; } }

    /* ---------------- empty state ---------------- */
    .intro { text-align: center; margin-bottom: 40px; animation: fade .45s ease-out; }

    .intro .mark {
      font-size: 1.6rem; color: var(--accent); line-height: 1;
      display: block; margin-bottom: 18px;
    }
    .intro h1 {
      font-family: 'Instrument Serif', Georgia, serif;
      font-weight: 400; font-size: clamp(1.9rem, 4.6vw, 2.5rem);
      line-height: 1.25; letter-spacing: -0.01em;
      color: var(--text); margin: 0;
    }
    .intro p {
      margin: 14px auto 0; max-width: 400px;
      color: var(--text-dim); font-size: 0.95rem; font-weight: 300; line-height: 1.65;
    }

    /* ---------------- suggestions ---------------- */
    .stButton > button {
      width: 100%;
      background: transparent;
      color: var(--text-dim);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 0.7rem 0.95rem;
      font-size: 0.875rem; font-weight: 400; text-align: left;
      transition: background .14s ease, border-color .14s ease, color .14s ease;
      box-shadow: none;
    }
    .stButton > button:hover {
      background: var(--raised);
      border-color: #4A4842;
      color: var(--text);
    }
    .stButton > button:active, .stButton > button:focus:not(:active) {
      border-color: var(--accent); color: var(--text);
    }

    /* ---------------- chat ---------------- */
    .who { display: none; }

    [data-testid="stChatMessage"] {
      background: transparent; border: none;
      padding: 0.35rem 0; margin-bottom: 1.1rem;
      animation: fade .28s ease-out;
    }
    /* the assistant simply speaks — no bubble, full width */
    [data-testid="stChatMessage"]:has(.who-user) [data-testid="stChatMessageContent"] {
      background: var(--raised);
      border-radius: 16px;
      padding: 0.8rem 1.05rem;
    }
    [data-testid="stChatMessage"] p {
      line-height: 1.72; color: var(--text);
      font-weight: 300; font-size: 1rem; letter-spacing: 0.003em;
    }
    [data-testid="stChatMessage"] strong { color: #fff; font-weight: 600; }
    [data-testid="stChatMessage"] li { line-height: 1.72; font-weight: 300; }

    /* ---------------- input ---------------- */
    [data-testid="stChatInput"] {
      border: 1px solid var(--line) !important;
      border-radius: 16px !important;
      background: var(--raised) !important;
      box-shadow: none;
      transition: border-color .15s ease;
    }
    [data-testid="stChatInput"]:focus-within {
      border-color: #55534C !important;
    }
    [data-testid="stChatInput"] textarea {
      font-size: 0.98rem; font-weight: 300; color: var(--text) !important;
    }

    /* ---------------- sources ---------------- */
    .srcs { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }
    .src {
      font-size: 0.75rem; font-weight: 400;
      padding: 3px 9px; border-radius: 7px;
      background: transparent; border: 1px solid var(--line);
      color: var(--text-dim); text-decoration: none;
      transition: color .14s ease, border-color .14s ease;
    }
    .src:hover { color: var(--text); border-color: #55534C; }

    /* ---------------- sidebar ---------------- */
    section[data-testid="stSidebar"] {
      background: var(--bg-side);
      border-right: 1px solid var(--line);
    }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.8rem; }

    .logo {
      display: flex; align-items: baseline; gap: 7px;
      font-size: 1.02rem; font-weight: 500; color: var(--text);
      letter-spacing: -0.01em; margin-bottom: 4px;
    }
    .logo i { font-style: normal; color: var(--accent); font-size: 0.9rem; }
    .logo-sub {
      font-size: 0.775rem; font-weight: 300; color: var(--text-dim);
      margin-bottom: 20px;
    }

    .foot {
      margin-top: 24px; padding-top: 16px; border-top: 1px solid var(--line);
      font-size: 0.72rem; font-weight: 300; color: var(--text-dim);
      line-height: 1.6;
    }
    .foot em { font-style: normal; color: var(--accent); }

    section[data-testid="stSidebar"] .stButton > button { text-align: center; }

    [data-testid="stSpinner"] > div { border-top-color: var(--accent) !important; }
    [data-testid="stCaptionContainer"] p {
      font-size: 0.78rem !important; color: var(--text-dim) !important;
    }

    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #3F3E3A; border-radius: 999px; }
    ::-webkit-scrollbar-thumb:hover { background: #55534C; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown(
        '<div class="logo"><i>✳</i> Allu AI</div>'
        '<div class="logo-sub">Everything about Allu Arjun</div>',
        unsafe_allow_html=True,
    )
    if st.button("New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    evidence_mode = st.toggle(
        "Evidence mode",
        value=True,
        help="Answers only from verified, cited sources — and says so honestly when unsure.",
    )
    st.markdown(
        '<div class="foot">A fan project, not affiliated with Allu Arjun.<br>'
        "<em>Thaggedhe Le</em></div>",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------ intro
intro_slot = st.empty()
chips_slot = st.empty()

if not st.session_state.messages:
    intro_slot.markdown(
        """
        <div class="intro">
          <span class="mark">✳</span>
          <h1>What would you like to know<br>about Allu Arjun?</h1>
          <p>Films, awards, dance and mass moments — answered from real
             sources, with the latest news when you need it.</p>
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
        top, bottom = st.columns(2), st.columns(2)
        for col, (label, question) in zip(top + bottom, SUGGESTIONS):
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
    # First question: clear the intro and the suggestions right away.
    if not st.session_state.messages:
        intro_slot.empty()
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
