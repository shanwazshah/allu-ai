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
    ("Best films", "🎬", "What are Allu Arjun's best movies of all time?"),
    ("National Award", "🏆", "Tell me the story of Allu Arjun's National Award win."),
    ("Signature moves", "🕺", "What are Allu Arjun's most famous dance steps?"),
    ("The Pushpa wave", "🔥", "Why did Pushpa become such a massive phenomenon?"),
    ("Family legacy", "🎞️", "Tell me about Allu Arjun's early life and film family."),
    ("Mass moments", "⚡", "What are Allu Arjun's best mass moments on screen?"),
]

ASSISTANT_AVATAR = "🔥"
USER_AVATAR = "👤"

st.set_page_config(
    page_title="Allu AI — Icon Star Universe", page_icon="🔥", layout="centered"
)

# Streamlit Community Cloud exposes secrets via st.secrets (not env vars); bridge
# them into os.environ so providers.py / websearch.py find them via os.getenv.
# Must run after set_page_config — accessing st.secrets counts as a st command.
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
    @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Outfit:wght@300;400;500;600;700&display=swap');

    /* ---- design tokens ------------------------------------------------ */
    :root {
      --ink-900: #07050A;
      --ink-800: #0C0810;
      --ink-700: #140D14;
      --surface: rgba(20, 13, 18, 0.72);
      --surface-2: rgba(28, 18, 22, 0.86);
      --ember: #FF5A1F;
      --ember-lit: #FF7A3D;
      --gold: #F0B44A;
      --gold-dim: rgba(240, 180, 74, 0.34);
      --wine: #5C1810;
      --cream: #F7F1EA;
      --muted: #A08C7D;
      --faint: rgba(160, 140, 125, 0.42);
      --hair: rgba(240, 180, 74, 0.16);
      --lift: 0 18px 50px rgba(0, 0, 0, 0.5);
    }

    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

    /* ---- ground: spotlight + deep vignette ----------------------------- */
    .stApp {
      background:
        radial-gradient(120% 70% at 50% -18%, rgba(255, 90, 31, 0.20) 0%, transparent 55%),
        radial-gradient(90% 55% at 50% -10%, rgba(240, 180, 74, 0.10) 0%, transparent 50%),
        linear-gradient(178deg, #0B0710 0%, #07050A 46%, #050308 100%);
    }

    /* film grain — the detail that stops it looking like a web template */
    .stApp::after {
      content: "";
      position: fixed; inset: 0; z-index: 0; pointer-events: none;
      opacity: 0.30; mix-blend-mode: overlay;
      background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='0.5'/%3E%3C/svg%3E");
    }

    html, body, [class*="css"], .stMarkdown, textarea, input, button {
      font-family: 'Outfit', system-ui, sans-serif;
    }

    .block-container {
      padding-top: 1.4rem; padding-bottom: 3rem; max-width: 940px;
      position: relative; z-index: 1;
    }

    @keyframes rise { from { opacity: 0; transform: translateY(14px); }
                      to   { opacity: 1; transform: translateY(0); } }
    @keyframes glow { 0%, 100% { opacity: 0.55; } 50% { opacity: 1; } }
    @keyframes pan  { 0% { background-position: 0% 50%; }
                      100% { background-position: 200% 50%; } }

    /* ---- hero ---------------------------------------------------------- */
    .hero { text-align: center; padding: 30px 0 6px; animation: rise 0.7s ease-out; }

    .eyebrow {
      display: inline-flex; align-items: center; gap: 10px;
      font-size: 0.6rem; font-weight: 600; letter-spacing: 0.42em;
      text-transform: uppercase; color: var(--gold);
      padding-bottom: 14px;
    }
    .eyebrow::before, .eyebrow::after {
      content: ""; width: 34px; height: 1px;
      background: linear-gradient(90deg, transparent, var(--gold-dim), transparent);
    }

    .wordmark {
      font-family: 'Bebas Neue', Impact, sans-serif;
      font-size: clamp(4.2rem, 15vw, 8.4rem);
      line-height: 0.82; margin: 0; letter-spacing: 0.06em;
      background: linear-gradient(100deg, #FFD98A 0%, #FF7A3D 26%, #FF3D0E 48%,
                                  #FF7A3D 70%, #FFD98A 100%);
      background-size: 220% auto;
      -webkit-background-clip: text; background-clip: text;
      -webkit-text-fill-color: transparent;
      animation: pan 9s linear infinite;
      filter: drop-shadow(0 10px 46px rgba(255, 61, 14, 0.42));
    }

    .tagline {
      color: var(--muted); font-size: 1rem; font-weight: 300;
      letter-spacing: 0.02em; line-height: 1.75;
      max-width: 540px; margin: 16px auto 0;
    }
    .tagline b { color: var(--cream); font-weight: 500; }

    /* letterbox hairline — filmic separator */
    .hair {
      height: 1px; margin: 26px auto 4px; max-width: 560px;
      background: linear-gradient(90deg, transparent, var(--hair) 18%,
                  var(--gold-dim) 50%, var(--hair) 82%, transparent);
    }

    .credits {
      display: flex; justify-content: center; gap: 26px; flex-wrap: wrap;
      margin-top: 18px;
    }
    .credit { text-align: center; }
    .credit b {
      display: block; font-family: 'Bebas Neue', sans-serif; font-size: 1.32rem;
      letter-spacing: 0.06em; color: var(--cream); line-height: 1.1;
    }
    .credit span {
      font-size: 0.58rem; letter-spacing: 0.24em; text-transform: uppercase;
      color: var(--faint);
    }

    /* ---- section label -------------------------------------------------- */
    .cue {
      display: flex; align-items: center; gap: 12px;
      margin: 34px 0 14px;
      font-size: 0.6rem; font-weight: 600; letter-spacing: 0.34em;
      text-transform: uppercase; color: var(--faint);
    }
    .cue::after {
      content: ""; flex: 1; height: 1px;
      background: linear-gradient(90deg, var(--hair), transparent);
    }

    /* ---- suggestion chips ---------------------------------------------- */
    .stButton > button {
      width: 100%;
      background: linear-gradient(168deg, rgba(32, 20, 26, 0.9), rgba(14, 9, 13, 0.9));
      color: var(--cream);
      border: 1px solid rgba(240, 180, 74, 0.15);
      border-radius: 16px;
      padding: 0.85rem 0.7rem;
      font-family: 'Outfit', sans-serif;
      font-weight: 500; font-size: 0.86rem; letter-spacing: 0.01em;
      transition: transform 0.22s cubic-bezier(.2,.8,.3,1),
                  border-color 0.22s ease, box-shadow 0.22s ease;
      box-shadow: 0 6px 20px rgba(0, 0, 0, 0.34);
    }
    .stButton > button:hover {
      transform: translateY(-3px);
      border-color: rgba(255, 90, 31, 0.6);
      color: #fff;
      box-shadow: 0 0 0 1px rgba(255, 90, 31, 0.35),
                  0 16px 38px rgba(255, 61, 14, 0.22);
    }
    .stButton > button:active { transform: translateY(-1px); }
    .stButton > button:focus:not(:active) {
      border-color: var(--ember); box-shadow: 0 0 0 2px rgba(255, 90, 31, 0.3);
    }

    /* ---- chat ----------------------------------------------------------- */
    [data-testid="stChatMessage"] {
      background: var(--surface);
      border: 1px solid rgba(255, 255, 255, 0.05);
      border-radius: 20px;
      padding: 1rem 1.15rem;
      margin-bottom: 0.75rem;
      backdrop-filter: blur(14px);
      box-shadow: var(--lift);
      animation: rise 0.4s ease-out;
    }
    /* Role markers: Streamlit only distinguishes user/assistant bubbles by
       hashed emotion-cache classes, which change between releases. We emit our
       own hidden marker instead so this styling cannot silently break. */
    .who { display: none; }

    /* assistant: gold rail on the left, like a pull-quote */
    [data-testid="stChatMessage"]:has(.who-ai) {
      background: linear-gradient(120deg, rgba(240, 180, 74, 0.06),
                  rgba(18, 11, 16, 0.9) 42%);
      border-left: 2px solid rgba(240, 180, 74, 0.5);
      border-radius: 6px 20px 20px 6px;
    }
    [data-testid="stChatMessage"]:has(.who-user) {
      background: linear-gradient(120deg, rgba(255, 90, 31, 0.09),
                  rgba(16, 10, 14, 0.88) 55%);
      border-color: rgba(255, 90, 31, 0.16);
      border-radius: 20px 6px 6px 20px;
    }
    [data-testid="stChatMessage"] p {
      line-height: 1.78; color: var(--cream); font-weight: 300; font-size: 0.97rem;
    }
    [data-testid="stChatMessage"] strong { color: #fff; font-weight: 600; }

    [data-testid="stChatInput"] {
      border: 1px solid rgba(240, 180, 74, 0.22) !important;
      border-radius: 18px !important;
      background: rgba(14, 9, 13, 0.92) !important;
      backdrop-filter: blur(14px);
      box-shadow: 0 12px 40px rgba(0, 0, 0, 0.42);
      transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="stChatInput"]:focus-within {
      border-color: rgba(255, 90, 31, 0.75) !important;
      box-shadow: 0 0 0 2px rgba(255, 90, 31, 0.16),
                  0 12px 44px rgba(255, 61, 14, 0.2);
    }
    [data-testid="stChatInput"] textarea {
      font-size: 0.98rem; font-weight: 300; color: var(--cream) !important;
    }

    /* ---- sources -------------------------------------------------------- */
    .srcs { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; margin-top: 12px; }
    .srcs-label {
      font-size: 0.56rem; letter-spacing: 0.28em; text-transform: uppercase;
      color: var(--faint); margin-right: 3px;
    }
    .src {
      font-size: 0.71rem; font-weight: 400; letter-spacing: 0.01em;
      padding: 4px 11px; border-radius: 999px;
      background: rgba(240, 180, 74, 0.06);
      border: 1px solid rgba(240, 180, 74, 0.2);
      color: var(--gold); text-decoration: none;
      transition: all 0.16s ease;
    }
    .src:hover {
      background: rgba(255, 90, 31, 0.16);
      border-color: var(--ember); color: #fff;
    }

    /* ---- sidebar -------------------------------------------------------- */
    section[data-testid="stSidebar"] {
      background: linear-gradient(180deg, #0C0810 0%, #060409 100%);
      border-right: 1px solid rgba(240, 180, 74, 0.09);
    }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }

    .plate { text-align: center; padding: 6px 0 22px; }
    .seal {
      width: 84px; height: 84px; margin: 0 auto 16px;
      border-radius: 50%;
      border: 1px solid rgba(240, 180, 74, 0.42);
      background: radial-gradient(circle at 34% 28%, rgba(240, 180, 74, 0.16),
                  rgba(255, 61, 14, 0.05) 62%, transparent);
      display: flex; align-items: center; justify-content: center;
      font-family: 'Bebas Neue', sans-serif; font-size: 2.1rem; letter-spacing: 0.06em;
      background-clip: padding-box;
      color: transparent;
      position: relative;
      animation: glow 5s ease-in-out infinite;
      box-shadow: inset 0 0 26px rgba(240, 180, 74, 0.1);
    }
    .seal span {
      background: linear-gradient(135deg, #FFD98A, #FF5A1F);
      -webkit-background-clip: text; background-clip: text;
      -webkit-text-fill-color: transparent;
      padding-left: 0.06em;
    }
    .plate-name {
      font-family: 'Bebas Neue', sans-serif; font-size: 1.16rem;
      letter-spacing: 0.3em; color: var(--cream); padding-left: 0.3em;
    }
    .plate-role {
      margin-top: 7px; font-size: 0.53rem; letter-spacing: 0.3em;
      text-transform: uppercase; color: var(--gold);
    }

    .side-cue {
      font-size: 0.55rem; font-weight: 600; letter-spacing: 0.28em;
      text-transform: uppercase; color: var(--faint);
      margin: 22px 0 10px; padding-bottom: 8px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }

    .colophon {
      margin-top: 26px; padding: 14px 12px; border-radius: 14px;
      background: rgba(240, 180, 74, 0.04);
      border: 1px solid rgba(240, 180, 74, 0.1);
      font-size: 0.68rem; font-weight: 300; color: var(--muted);
      line-height: 1.65; text-align: center;
    }
    .colophon b { color: var(--gold); font-weight: 600; letter-spacing: 0.06em; }

    [data-testid="stSidebar"] label[data-baseweb="checkbox"] {
      background: rgba(255, 90, 31, 0.07) !important;
      border: 1px solid rgba(255, 90, 31, 0.18) !important;
      border-radius: 12px !important; padding: 10px 12px !important;
    }

    [data-testid="stSpinner"] > div { border-top-color: var(--ember) !important; }
    [data-testid="stCaptionContainer"] p {
      font-size: 0.72rem !important; color: var(--faint) !important;
      letter-spacing: 0.04em;
    }

    ::-webkit-scrollbar { width: 7px; height: 7px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb {
      background: rgba(240, 180, 74, 0.22); border-radius: 999px;
    }
    ::-webkit-scrollbar-thumb:hover { background: rgba(255, 90, 31, 0.5); }

    @media (max-width: 640px) {
      .credits { gap: 16px; }
      .tagline { font-size: 0.92rem; }
    }
    @media (prefers-reduced-motion: reduce) {
      .wordmark, .seal, .hero, [data-testid="stChatMessage"] { animation: none; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        """
        <div class="plate">
          <div class="seal"><span>AA</span></div>
          <div class="plate-name">ALLU&nbsp;AI</div>
          <div class="plate-role">Icon Star Universe</div>
        </div>
        <div class="side-cue">Settings</div>
        """,
        unsafe_allow_html=True,
    )
    evidence_mode = st.toggle(
        "🔎 Evidence Mode",
        value=True,
        help="Answers only from verified, cited sources — honest abstention otherwise.",
    )
    st.markdown('<div class="side-cue">Session</div>', unsafe_allow_html=True)
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown(
        """
        <div class="colophon">
          A fan project · not affiliated with Allu Arjun<br>
          <b>THAGGEDHE LE</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

HERO_COMPACT = """
        <div class="hero" style="padding:16px 0 0;">
          <div class="wordmark" style="font-size:clamp(2rem,6vw,2.9rem);">ALLU&nbsp;AI</div>
          <div class="hair" style="margin:14px auto 0;"></div>
        </div>
        """

# A placeholder so the hero can collapse the moment the first question is asked,
# rather than a rerun later.
hero_slot = st.empty()
chips_slot = st.empty()

if not st.session_state.messages:
    hero_slot.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Icon Star Universe</div>
          <div class="wordmark">ALLU&nbsp;AI</div>
          <div class="tagline">
            Films, awards, dance and mass moments — answered from
            <b>cited sources</b>, with <b>live news</b> when the story is still unfolding.
          </div>
          <div class="hair"></div>
          <div class="credits">
            <div class="credit"><b>1,130</b><span>Verified passages</span></div>
            <div class="credit"><b>Cited</b><span>Every answer</span></div>
            <div class="credit"><b>Live</b><span>Web when needed</span></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    hero_slot.markdown(HERO_COMPACT, unsafe_allow_html=True)

if not get_pipeline().router.providers:
    st.error(
        "No API keys found! Copy `.env.example` to `.env` and add at least a "
        "GROQ_API_KEY (OpenRouter, Mistral, and Gemini keys also work)."
    )
    st.stop()

prompt = None
if not st.session_state.messages:
    with chips_slot.container():
        st.markdown('<div class="cue">Open with</div>', unsafe_allow_html=True)
        for col, (label, icon, question) in zip(
            st.columns(3) + st.columns(3), SUGGESTIONS
        ):
            if col.button(f"{icon}  {label}", use_container_width=True):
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
        icon = "◈" if hit.get("web") else "◆"
        chips.append(
            f'<a class="src" href="{url}" target="_blank" '
            f'rel="noopener">{icon} {name}</a>'
        )
    if chips:
        st.markdown(
            '<div class="srcs"><span class="srcs-label">Sources</span>'
            + "".join(chips)
            + "</div>",
            unsafe_allow_html=True,
        )


def role_marker(role):
    """Stable hook for per-role bubble styling (see .who-* in the CSS)."""
    cls = "who-ai" if role == "assistant" else "who-user"
    return f'<span class="who {cls}"></span>'


for message in st.session_state.messages:
    avatar = ASSISTANT_AVATAR if message["role"] == "assistant" else USER_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(role_marker(message["role"]) + message["content"],
                    unsafe_allow_html=True)
        if message.get("evidence"):
            show_sources(message["evidence"])

typed = st.chat_input("Ask anything about the Icon Star…")
if typed:
    prompt = typed

if prompt:
    # First question: retire the full-size hero and the opener chips immediately.
    if not st.session_state.messages:
        chips_slot.empty()
        hero_slot.markdown(HERO_COMPACT, unsafe_allow_html=True)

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
            with st.spinner("Consulting the evidence…"):
                ctx = pipeline.prepare(prompt, history, evidence_mode)
            if ctx.used_web:
                st.caption("◈ Searched the web for the latest")
            reply = st.write_stream(pipeline.stream(ctx))
            result = pipeline.finalize(ctx, reply)
        except Exception:
            traceback.print_exc()
            st.session_state.messages.pop()
            st.error("Something broke on our side. Try again, Allu Army!")
        else:
            if not result.answer:
                st.session_state.messages.pop()
                st.warning(
                    "All engines are busy right now, Allu Army. "
                    "Wait a few minutes and ask again!"
                )
            else:
                if result.sources:
                    show_sources(result.sources)
                st.session_state.messages.append(
                    {"role": "assistant", "content": result.answer,
                     "evidence": result.sources}
                )
