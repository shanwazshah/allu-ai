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

# (icon, title, prompt)
EXPLORE = [
    ("🎬", "Best Films", "What are Allu Arjun's best movies of all time?"),
    ("🏆", "National Award", "Tell me the story of Allu Arjun's National Award win."),
    ("💃", "Signature Moves", "What are Allu Arjun's most famous dance steps?"),
    ("🔥", "The Pushpa Wave", "Why did Pushpa become such a massive phenomenon?"),
    ("🌳", "Family Legacy", "Tell me about Allu Arjun's early life and film family."),
    ("⚡", "Mass Moments", "What are Allu Arjun's best mass moments on screen?"),
    ("❝", "Iconic Dialogues", "What are Allu Arjun's most iconic dialogues?"),
    ("📰", "Live News", "What is the latest news about Allu Arjun?"),
]

NAV = [
    ("⌂", "Home", None),
    ("✦", "Awards", "Tell me about all the awards Allu Arjun has won."),
    ("◈", "Live News", "What is the latest news about Allu Arjun?"),
    ("❖", "Moments", "What are Allu Arjun's greatest mass moments on screen?"),
    ("✧", "Filmography", "Give me an overview of Allu Arjun's filmography."),
]

# st.chat_message accepts an emoji, an image URL or a path -- decorative
# Unicode symbols like "✦" are rejected as an unloadable image.
ASSISTANT_AVATAR = "👑"
USER_AVATAR = "👤"

st.set_page_config(
    page_title="Allu AI — Icon Star Universe", page_icon="✦", layout="centered"
)

# Streamlit Community Cloud exposes secrets via st.secrets (not env vars); bridge
# them into os.environ so providers.py / websearch.py find them via os.getenv.
# Must run after set_page_config — accessing st.secrets counts as a st command.
# Skipped entirely when .env already supplied the keys, because merely reading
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
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;500;600;700&family=Great+Vibes&family=Outfit:wght@200;300;400;500;600&display=swap');

    /* ---- royal token set ---------------------------------------------- */
    :root {
      --void:      #080604;
      --obsidian:  #0C0A07;
      --panel:     #13100B;
      --panel-2:   #191409;
      --gold:      #D4AF37;
      --gold-lit:  #F0D07A;
      --gold-deep: #8A6D22;
      --gold-haze: rgba(212, 175, 55, 0.14);
      --gold-edge: rgba(212, 175, 55, 0.26);
      --cream:     #F4EADA;
      --muted:     #9C8A70;
      --faint:     rgba(156, 138, 112, 0.5);
    }

    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

    /* ---- ground -------------------------------------------------------- */
    .stApp {
      background:
        radial-gradient(90% 52% at 50% -12%, rgba(212, 175, 55, 0.11) 0%, transparent 58%),
        radial-gradient(70% 40% at 82% 8%,  rgba(212, 175, 55, 0.05) 0%, transparent 60%),
        linear-gradient(180deg, #0C0A07 0%, #080604 55%, #050402 100%);
    }
    /* woven damask texture — royal, and no image file */
    .stApp::after {
      content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none;
      opacity: 0.4;
      background-image:
        repeating-linear-gradient(45deg,  rgba(212,175,55,0.022) 0 2px, transparent 2px 8px),
        repeating-linear-gradient(-45deg, rgba(212,175,55,0.022) 0 2px, transparent 2px 8px);
    }

    html, body, [class*="css"], .stMarkdown, textarea, input, button {
      font-family: 'Outfit', system-ui, sans-serif;
    }
    .block-container {
      padding-top: 1.1rem; padding-bottom: 2.4rem; max-width: 900px;
      position: relative; z-index: 1;
    }

    @keyframes rise { from {opacity:0; transform:translateY(12px);} to {opacity:1; transform:none;} }
    @keyframes shine { 0% {background-position:0% 50%;} 100% {background-position:200% 50%;} }
    @keyframes breathe { 0%,100% {opacity:.5;} 50% {opacity:1;} }

    /* ---- ornament ------------------------------------------------------- */
    .filigree {
      display: flex; align-items: center; justify-content: center; gap: 12px;
      margin: 20px auto; max-width: 460px; color: var(--gold);
    }
    .filigree::before, .filigree::after {
      content: ""; flex: 1; height: 1px;
      background: linear-gradient(90deg, transparent, var(--gold-edge) 45%, transparent);
    }
    .filigree span { font-size: 0.62rem; letter-spacing: 0.3em; opacity: 0.85; }

    /* ---- hero ----------------------------------------------------------- */
    .crest { text-align: center; padding: 26px 0 2px; animation: rise .7s ease-out; }

    .crest-mark {
      font-family: 'Cinzel', serif; font-weight: 700;
      font-size: 1.5rem; letter-spacing: 0.24em; padding-left: .24em;
      background: linear-gradient(135deg, var(--gold-lit), var(--gold), var(--gold-deep));
      -webkit-background-clip: text; background-clip: text;
      -webkit-text-fill-color: transparent;
    }

    .crown {
      font-size: 0.86rem; color: var(--gold); opacity: .8; letter-spacing: .3em;
    }

    .royal-title {
      font-family: 'Cinzel', serif; font-weight: 700;
      font-size: clamp(2.9rem, 9.5vw, 5rem);
      line-height: 1.02; margin: 10px 0 0; letter-spacing: 0.14em;
      padding-left: 0.14em;
      background: linear-gradient(100deg, #FBE9B0 0%, #D4AF37 26%, #8A6D22 44%,
                                  #F0D07A 62%, #D4AF37 80%, #FBE9B0 100%);
      background-size: 220% auto;
      -webkit-background-clip: text; background-clip: text;
      -webkit-text-fill-color: transparent;
      animation: shine 11s linear infinite;
      filter: drop-shadow(0 6px 34px rgba(212, 175, 55, 0.24));
    }

    .royal-sub {
      margin-top: 10px; font-family: 'Cinzel', serif; font-weight: 400;
      font-size: 0.66rem; letter-spacing: 0.46em; padding-left: 0.46em;
      color: var(--gold); opacity: 0.9;
    }

    .royal-lede {
      color: var(--muted); font-size: 0.97rem; font-weight: 300; line-height: 1.8;
      max-width: 520px; margin: 18px auto 0;
    }
    .royal-lede b { color: var(--cream); font-weight: 500; }

    /* ---- stat plaques ---------------------------------------------------- */
    .plaques { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 22px 0 6px; }
    .plaque {
      text-align: center; padding: 16px 10px 14px; border-radius: 12px;
      background: linear-gradient(170deg, rgba(212,175,55,.07), rgba(12,10,7,.6));
      border: 1px solid var(--gold-edge);
      box-shadow: inset 0 1px 0 rgba(240,208,122,.1), 0 10px 26px rgba(0,0,0,.4);
    }
    .plaque b {
      display: block; font-family: 'Cinzel', serif; font-size: 1.34rem; font-weight: 700;
      color: var(--gold-lit); letter-spacing: .04em; line-height: 1.1;
    }
    .plaque span {
      display: block; margin-top: 6px; font-size: 0.52rem; letter-spacing: 0.22em;
      text-transform: uppercase; color: var(--faint); line-height: 1.5;
    }

    /* ---- explore cards (styled st.button) -------------------------------- */
    .stButton > button {
      width: 100%; min-height: 88px;
      white-space: pre-line;           /* lets "icon \n label" stack */
      background: linear-gradient(168deg, var(--panel-2) 0%, rgba(9,7,5,.96) 100%);
      color: var(--cream);
      border: 1px solid var(--gold-edge);
      border-radius: 14px;
      padding: 0.9rem 0.6rem;
      font-family: 'Outfit', sans-serif; font-weight: 400;
      font-size: 0.78rem; letter-spacing: 0.12em; text-transform: uppercase;
      line-height: 1.9;
      transition: transform .22s cubic-bezier(.2,.8,.3,1), border-color .22s, box-shadow .22s;
      box-shadow: 0 8px 22px rgba(0,0,0,.42), inset 0 1px 0 rgba(240,208,122,.06);
    }
    .stButton > button:hover {
      transform: translateY(-3px);
      border-color: var(--gold);
      color: var(--gold-lit);
      box-shadow: 0 0 0 1px var(--gold-edge), 0 16px 36px rgba(212,175,55,.16),
                  inset 0 1px 0 rgba(240,208,122,.14);
    }
    .stButton > button:active { transform: translateY(-1px); }

    /* sidebar nav buttons read as a list, not as cards */
    section[data-testid="stSidebar"] .stButton > button {
      min-height: 0; padding: .58rem .8rem; text-align: left;
      font-size: 0.76rem; letter-spacing: .1em; text-transform: none;
      border-radius: 10px; line-height: 1.4;
      background: transparent; border-color: transparent; color: var(--muted);
      box-shadow: none;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
      transform: none; background: var(--gold-haze);
      border-color: var(--gold-edge); color: var(--gold-lit);
      box-shadow: none;
    }

    /* ---- chat ------------------------------------------------------------ */
    .who { display: none; }
    [data-testid="stChatMessage"] {
      background: rgba(19, 16, 11, .72);
      border: 1px solid rgba(212, 175, 55, .1);
      border-radius: 14px; padding: 1rem 1.15rem; margin-bottom: .7rem;
      backdrop-filter: blur(12px);
      box-shadow: 0 12px 34px rgba(0,0,0,.42);
      animation: rise .38s ease-out;
    }
    [data-testid="stChatMessage"]:has(.who-ai) {
      background: linear-gradient(118deg, rgba(212,175,55,.06), rgba(14,11,8,.9) 44%);
      border-left: 2px solid var(--gold); border-radius: 4px 14px 14px 4px;
    }
    [data-testid="stChatMessage"]:has(.who-user) {
      background: linear-gradient(118deg, rgba(244,234,218,.05), rgba(12,10,7,.88) 52%);
      border-radius: 14px 4px 4px 14px;
    }
    [data-testid="stChatMessage"] p {
      line-height: 1.8; color: var(--cream); font-weight: 300; font-size: .96rem;
    }
    [data-testid="stChatMessage"] strong { color: var(--gold-lit); font-weight: 600; }

    [data-testid="stChatInput"] {
      border: 1px solid var(--gold-edge) !important; border-radius: 14px !important;
      background: rgba(13, 10, 7, .94) !important; backdrop-filter: blur(12px);
      box-shadow: 0 14px 40px rgba(0,0,0,.5);
    }
    [data-testid="stChatInput"]:focus-within {
      border-color: var(--gold) !important;
      box-shadow: 0 0 0 2px rgba(212,175,55,.16), 0 14px 44px rgba(212,175,55,.12);
    }
    [data-testid="stChatInput"] textarea {
      font-size: .96rem; font-weight: 300; color: var(--cream) !important;
    }

    /* ---- sources --------------------------------------------------------- */
    .srcs { display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin-top:11px; }
    .srcs-label {
      font-size:.52rem; letter-spacing:.26em; text-transform:uppercase;
      color:var(--faint); margin-right:2px;
    }
    .src {
      font-size:.69rem; font-weight:300; padding:3px 10px; border-radius:999px;
      background: rgba(212,175,55,.05); border:1px solid rgba(212,175,55,.2);
      color: var(--gold); text-decoration:none; transition: all .16s ease;
    }
    .src:hover { background: rgba(212,175,55,.16); border-color: var(--gold); color: var(--cream); }

    /* ---- sidebar --------------------------------------------------------- */
    section[data-testid="stSidebar"] {
      background: linear-gradient(180deg, #100D09 0%, #070503 100%);
      border-right: 1px solid rgba(212,175,55,.12);
    }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

    .sigil { text-align:center; padding: 4px 0 18px; }
    .sigil-aa {
      font-family:'Cinzel', serif; font-weight:700; font-size:2.5rem;
      letter-spacing:.1em; padding-left:.1em; line-height:1;
      background: linear-gradient(135deg, #FBE9B0, #D4AF37 52%, #8A6D22);
      -webkit-background-clip:text; background-clip:text;
      -webkit-text-fill-color:transparent;
      filter: drop-shadow(0 4px 18px rgba(212,175,55,.3));
    }
    .sigil-name {
      margin-top:8px; font-family:'Cinzel',serif; font-weight:600;
      font-size:.86rem; letter-spacing:.3em; padding-left:.3em; color:var(--cream);
    }
    .sigil-role {
      margin-top:5px; font-size:.5rem; letter-spacing:.28em;
      text-transform:uppercase; color:var(--gold); opacity:.85;
    }
    .rule {
      height:1px; margin:16px 0;
      background:linear-gradient(90deg,transparent,var(--gold-edge),transparent);
    }
    .side-cue {
      font-size:.5rem; font-weight:500; letter-spacing:.28em; text-transform:uppercase;
      color:var(--faint); margin:16px 0 8px;
    }

    /* the signature — a real font, not an image */
    .autograph {
      font-family:'Great Vibes', cursive; font-size:2.2rem; line-height:1.1;
      text-align:center; margin-top:6px;
      background: linear-gradient(120deg, #F0D07A, #D4AF37 60%, #8A6D22);
      -webkit-background-clip:text; background-clip:text;
      -webkit-text-fill-color:transparent;
      filter: drop-shadow(0 3px 12px rgba(212,175,55,.24));
    }
    .creed {
      margin-top:10px; text-align:center; font-size:.52rem; letter-spacing:.3em;
      text-transform:uppercase; color:var(--gold); opacity:.8;
    }

    [data-testid="stSidebar"] label[data-baseweb="checkbox"] {
      background: var(--gold-haze) !important;
      border: 1px solid var(--gold-edge) !important;
      border-radius: 10px !important; padding: 9px 11px !important;
    }

    /* ---- footer ---------------------------------------------------------- */
    .colophon {
      margin-top: 30px; text-align:center;
      font-size:.5rem; letter-spacing:.34em; text-transform:uppercase;
      color:var(--faint);
    }
    .colophon .crown { display:block; margin-bottom:8px; font-size:.8rem; }

    [data-testid="stSpinner"] > div { border-top-color: var(--gold) !important; }
    [data-testid="stCaptionContainer"] p {
      font-size:.7rem !important; color:var(--faint) !important; letter-spacing:.04em;
    }
    ::-webkit-scrollbar { width:7px; height:7px; }
    ::-webkit-scrollbar-track { background:transparent; }
    ::-webkit-scrollbar-thumb { background:rgba(212,175,55,.22); border-radius:999px; }
    ::-webkit-scrollbar-thumb:hover { background:rgba(212,175,55,.45); }

    @media (max-width: 640px) {
      .plaques { grid-template-columns: 1fr; }
      .royal-title { letter-spacing:.08em; }
    }
    @media (prefers-reduced-motion: reduce) {
      .royal-title, .crest, [data-testid="stChatMessage"] { animation: none; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------- sidebar
nav_prompt = None
with st.sidebar:
    st.markdown(
        """
        <div class="sigil">
          <div class="sigil-aa">AA</div>
          <div class="sigil-name">ALLU&nbsp;AI</div>
          <div class="sigil-role">Icon Star Universe</div>
        </div>
        <div class="rule"></div>
        """,
        unsafe_allow_html=True,
    )

    for icon, label, question in NAV:
        if st.button(f"{icon}   {label}", use_container_width=True, key=f"nav_{label}"):
            if question is None:
                st.session_state.messages = []
                st.rerun()
            else:
                nav_prompt = question

    st.markdown('<div class="side-cue">Settings</div>', unsafe_allow_html=True)
    evidence_mode = st.toggle(
        "Evidence Mode",
        value=True,
        help="Answers only from verified, cited sources — honest abstention otherwise.",
    )

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="autograph">Allu Arjun</div>
        <div class="creed">Thaggedhe Le</div>
        """,
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------- hero
hero_slot = st.empty()
explore_slot = st.empty()

HERO_CREST = """
<div class="crest">
  <div class="crown">✦</div>
  <div class="royal-title">ALLU&nbsp;AI</div>
  <div class="royal-sub">Icon Star Universe</div>
  <div class="royal-lede">
    Your companion for everything <b>Allu Arjun</b> — films, awards, dance and
    mass moments, answered from <b>cited sources</b>, with <b>live news</b>
    when the story is still unfolding.
  </div>
  <div class="plaques">
    <div class="plaque"><b>1,130+</b><span>Verified passages</span></div>
    <div class="plaque"><b>Cited</b><span>Every answer</span></div>
    <div class="plaque"><b>Live</b><span>Web when needed</span></div>
  </div>
</div>
"""

HERO_SLIM = """
<div class="crest" style="padding:14px 0 0;">
  <div class="royal-title" style="font-size:clamp(1.7rem,5vw,2.3rem);">ALLU&nbsp;AI</div>
  <div class="royal-sub" style="font-size:.55rem;">Icon Star Universe</div>
  <div class="filigree"><span>✦</span></div>
</div>
"""

if st.session_state.messages:
    hero_slot.markdown(HERO_SLIM, unsafe_allow_html=True)
else:
    hero_slot.markdown(HERO_CREST, unsafe_allow_html=True)

if not get_pipeline().router.providers:
    st.error(
        "No API keys found! Copy `.env.example` to `.env` and add at least a "
        "GROQ_API_KEY (OpenRouter, Mistral, and Gemini keys also work)."
    )
    st.stop()

# --------------------------------------------------------------- explore grid
prompt = nav_prompt
if not st.session_state.messages:
    with explore_slot.container():
        st.markdown(
            '<div class="filigree"><span>EXPLORE THE UNIVERSE</span></div>',
            unsafe_allow_html=True,
        )
        rows = [EXPLORE[:4], EXPLORE[4:]]
        for row in rows:
            for col, (icon, title, question) in zip(st.columns(4), row):
                if col.button(f"{icon}\n{title}", use_container_width=True,
                              key=f"ex_{title}"):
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
    return f'<span class="who who-{"ai" if role == "assistant" else "user"}"></span>'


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
    # First question: retire the crest and the explore grid immediately.
    if not st.session_state.messages:
        explore_slot.empty()
        hero_slot.markdown(HERO_SLIM, unsafe_allow_html=True)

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
            with st.spinner("Consulting the archive…"):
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

st.markdown(
    '<div class="colophon"><span class="crown">♛</span>'
    "Powered by passion &nbsp;·&nbsp; driven by fans</div>",
    unsafe_allow_html=True,
)
