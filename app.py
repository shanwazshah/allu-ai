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
    ("🎬 His best movies", "What are Allu Arjun's best movies of all time?"),
    ("🏆 National Award story", "Tell me the story of Allu Arjun's National Award win."),
    ("🕺 Famous dance steps", "What are Allu Arjun's most famous dance steps?"),
    ("🔥 The Pushpa phenomenon", "Why did Pushpa become such a massive phenomenon?"),
    ("👶 Early life & family", "Tell me about Allu Arjun's early life and film family."),
    ("💥 Best mass moments", "What are Allu Arjun's best mass moments on screen?"),
]

ASSISTANT_AVATAR = "🔥"
USER_AVATAR = "🙋"

st.set_page_config(
    page_title="Allu AI — Icon Star Universe", page_icon="🔥", layout="centered"
)

# Streamlit Community Cloud exposes secrets via st.secrets (not env vars); bridge
# them into os.environ so providers.py / websearch.py find them via os.getenv.
# No-op locally (falls back to .env) and on HF Spaces (secrets already env vars).
# Must run after set_page_config — accessing st.secrets counts as a st command.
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
    @import url('https://fonts.googleapis.com/css2?family=Anton&family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
      --fire: #FF6A00;
      --fire-bright: #FF8C2A;
      --gold: #FFC03A;
      --gold-soft: #FFB300;
      --ember: #FF2D0E;
      --bg-deep: #050308;
      --surface: rgba(18, 10, 14, 0.78);
      --surface-strong: rgba(24, 13, 16, 0.92);
      --glass-border: rgba(255, 106, 0, 0.22);
      --text-primary: #FFF5EB;
      --text-muted: #D4B7A3;
      --glow: rgba(255, 106, 0, 0.35);
    }

    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

    .stApp {
      background:
        radial-gradient(1000px 580px at 12% -10%, rgba(255, 45, 14, 0.24) 0%, transparent 58%),
        radial-gradient(780px 460px at 88% -2%, rgba(255, 192, 58, 0.16) 0%, transparent 48%),
        linear-gradient(140deg, #070309 0%, #13070f 34%, #040205 100%);
    }

    .stApp::before {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      z-index: 0;
      background-image:
        radial-gradient(1px 1px at 22% 30%, rgba(255, 192, 58, 0.45) 0%, transparent 100%),
        radial-gradient(1px 1px at 72% 20%, rgba(255, 106, 0, 0.35) 0%, transparent 100%),
        radial-gradient(1px 1px at 40% 72%, rgba(255, 140, 42, 0.30) 0%, transparent 100%),
        radial-gradient(1px 1px at 84% 64%, rgba(255, 192, 58, 0.25) 0%, transparent 100%);
      animation: drift 18s ease-in-out infinite alternate;
    }

    @keyframes drift {
      0% { opacity: 0.45; transform: translateY(0); }
      100% { opacity: 0.9; transform: translateY(-8px); }
    }

    @keyframes shimmer {
      0% { background-position: 0% 50%; }
      100% { background-position: 200% 50%; }
    }

    @keyframes pulse-glow {
      0%, 100% { box-shadow: 0 0 20px rgba(255, 106, 0, 0.15), inset 0 1px 0 rgba(255, 255, 255, 0.04); }
      50% { box-shadow: 0 0 34px rgba(255, 106, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.06); }
    }

    @keyframes msg-in {
      from { opacity: 0; transform: translateY(8px); }
      to { opacity: 1; transform: translateY(0); }
    }

    html, body, [class*="css"], .stMarkdown, textarea, input {
      font-family: 'Inter', system-ui, sans-serif;
    }

    .block-container {
      padding-top: 1.2rem;
      padding-bottom: 2.4rem;
      max-width: 960px;
    }

    section[data-testid="stSidebar"] {
      background: linear-gradient(180deg, rgba(12, 6, 9, 0.98) 0%, rgba(5, 3, 8, 0.99) 100%);
      border-right: 1px solid rgba(255, 106, 0, 0.12);
    }

    section[data-testid="stSidebar"] .block-container { padding-top: 1.1rem; }

    .hero-shell {
      position: relative;
      margin: 6px 0 24px;
      padding: 22px 22px 24px;
      border-radius: 28px;
      background: linear-gradient(135deg, rgba(255, 106, 0, 0.16) 0%, rgba(255, 192, 58, 0.08) 100%);
      border: 1px solid rgba(255, 106, 0, 0.22);
      overflow: hidden;
      backdrop-filter: blur(16px);
      box-shadow: 0 24px 70px rgba(0, 0, 0, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    }

    .hero-shell::after {
      content: "";
      position: absolute;
      inset: 0;
      background: linear-gradient(120deg, transparent 0%, rgba(255,255,255,0.04) 40%, transparent 100%);
      transform: translateX(-100%);
      animation: sweep 7s linear infinite;
    }

    @keyframes sweep {
      100% { transform: translateX(100%); }
    }

    .hero-orb {
      position: absolute;
      border-radius: 50%;
      filter: blur(10px);
      opacity: 0.8;
      pointer-events: none;
    }

    .orb-one {
      width: 220px; height: 220px;
      background: radial-gradient(circle, rgba(255, 106, 0, 0.32), transparent 70%);
      top: -70px; left: -60px;
      animation: drift 8s ease-in-out infinite alternate;
    }

    .orb-two {
      width: 260px; height: 260px;
      background: radial-gradient(circle, rgba(255, 192, 58, 0.2), transparent 70%);
      bottom: -90px; right: -90px;
      animation: drift 10s ease-in-out infinite alternate-reverse;
    }

    .hero-panel { position: relative; z-index: 1; text-align: center; }

    .hero-badge {
      display: inline-flex; align-items: center; gap: 8px;
      letter-spacing: 0.24em; font-size: 0.62rem; font-weight: 700;
      color: var(--gold-soft);
      border: 1px solid rgba(255, 192, 58, 0.35);
      background: linear-gradient(135deg, rgba(255, 106, 0, 0.14), rgba(255, 192, 58, 0.06));
      padding: 7px 16px; border-radius: 999px; text-transform: uppercase;
      margin-bottom: 16px;
      backdrop-filter: blur(8px);
      animation: pulse-glow 4s ease-in-out infinite;
    }

    .hero-title {
      font-family: 'Anton', Impact, sans-serif;
      font-size: clamp(3.8rem, 13vw, 6.8rem);
      line-height: 0.84; margin: 0; letter-spacing: 0.04em;
      background: linear-gradient(90deg, #FF2D0E 0%, #FF6A00 35%, #FFC03A 65%, #FF6A00 85%, #FF2D0E 100%);
      background-size: 200% auto;
      -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
      filter: drop-shadow(0 8px 40px rgba(255, 61, 14, 0.5));
      animation: shimmer 6s linear infinite;
    }

    .hero-title-sm {
      font-family: 'Anton', Impact, sans-serif;
      font-size: clamp(1.9rem, 6vw, 2.6rem);
      line-height: 1; margin: 0; letter-spacing: 0.08em;
      background: linear-gradient(135deg, #FF2D0E 0%, #FF6A00 50%, #FFC03A 100%);
      -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
    }

    .hero-sub {
      color: var(--text-muted); font-size: 1.05rem; margin-top: 12px;
      font-weight: 500; line-height: 1.7; max-width: 740px; margin-left: auto; margin-right: auto;
    }
    .hero-sub b { color: var(--fire-bright); font-weight: 700; }

    .pill-row {
      display: flex; flex-wrap: wrap; gap: 8px; justify-content: center;
      margin-top: 16px;
    }

    .pill {
      padding: 7px 12px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(255, 255, 255, 0.08);
      color: var(--text-primary);
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.02em;
    }

    .hero-stats {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-top: 18px;
    }

    .hero-stat {
      padding: 12px 10px;
      border-radius: 16px;
      background: rgba(8, 4, 6, 0.5);
      border: 1px solid rgba(255, 255, 255, 0.06);
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.04);
    }

    .hero-stat strong {
      display: block;
      font-size: 0.92rem;
      color: var(--text-primary);
      margin-bottom: 3px;
    }

    .hero-stat span {
      font-size: 0.74rem;
      color: var(--text-muted);
      display: block;
    }

    .welcome-grid {
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px;
      margin: 10px 0 24px;
    }

    @media (max-width: 640px) {
      .welcome-grid { grid-template-columns: 1fr; }
      .hero-stats { grid-template-columns: 1fr; }
    }

    .welcome-card {
      background: linear-gradient(180deg, rgba(17, 10, 14, 0.9) 0%, rgba(10, 6, 8, 0.9) 100%);
      border: 1px solid rgba(255, 106, 0, 0.18);
      border-radius: 18px;
      padding: 18px 16px;
      text-align: center;
      backdrop-filter: blur(12px);
      transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.18);
    }
    .welcome-card:hover {
      transform: translateY(-3px);
      border-color: rgba(255, 106, 0, 0.42);
      box-shadow: 0 16px 36px rgba(255, 61, 14, 0.14);
    }
    .welcome-icon { font-size: 1.6rem; margin-bottom: 8px; display: block; }
    .welcome-label {
      font-size: 0.72rem; font-weight: 700; letter-spacing: 0.14em;
      text-transform: uppercase; color: var(--gold-soft);
    }
    .welcome-desc { font-size: 0.82rem; color: var(--text-muted); margin-top: 6px; line-height: 1.4; }

    .section-label {
      font-size: 0.68rem; font-weight: 700; letter-spacing: 0.24em;
      text-transform: uppercase; color: rgba(255, 176, 48, 0.78);
      margin: 8px 0 12px; text-align: center;
    }

    .brand {
      text-align: center; padding: 22px 14px 24px; margin: 0 0 18px;
      border: 1px solid rgba(255, 106, 0, 0.25); border-radius: 22px;
      background:
        radial-gradient(130% 90% at 50% 0%, rgba(255, 106, 0, 0.18), transparent 72%),
        var(--surface);
      backdrop-filter: blur(14px);
      box-shadow: 0 16px 40px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    }
    .brand-ring {
      width: 72px; height: 72px; margin: 0 auto 12px;
      border-radius: 50%;
      border: 2px solid rgba(255, 192, 58, 0.4);
      background: radial-gradient(circle at 30% 30%, rgba(255, 192, 58, 0.2), rgba(255, 45, 14, 0.08));
      display: flex; align-items: center; justify-content: center;
      font-size: 1.8rem;
      box-shadow: 0 0 24px rgba(255, 106, 0, 0.25);
    }
    .brand-aa {
      font-family: 'Anton', Impact, sans-serif; font-size: 3.6rem; line-height: 0.88;
      letter-spacing: 0.06em; margin: 0 0 6px; padding-left: 0.06em;
      background: linear-gradient(135deg, #FF2D0E 0%, #FF6A00 50%, #FFC03A 100%);
      -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
      filter: drop-shadow(0 4px 22px rgba(255, 61, 14, 0.42));
    }
    .brand-name {
      font-family: 'Anton', Impact, sans-serif; letter-spacing: 0.28em;
      font-size: 0.95rem; color: var(--text-primary); padding-left: 0.28em;
    }
    .brand-tag {
      margin-top: 8px; font-size: 0.58rem; letter-spacing: 0.28em;
      text-transform: uppercase; color: var(--fire-bright); font-weight: 700;
    }

    .sidebar-section {
      font-size: 0.62rem; font-weight: 700; letter-spacing: 0.2em;
      text-transform: uppercase; color: rgba(203, 182, 169, 0.55);
      margin: 18px 0 10px; padding-bottom: 6px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    }

    .sidebar-foot {
      margin-top: 20px; padding: 14px; border-radius: 14px;
      background: rgba(255, 106, 0, 0.05);
      border: 1px solid rgba(255, 106, 0, 0.12);
      font-size: 0.72rem; color: var(--text-muted); line-height: 1.5; text-align: center;
    }

    .stButton > button {
      background: linear-gradient(180deg, rgba(28, 14, 18, 0.95) 0%, rgba(18, 10, 14, 0.95) 100%);
      color: var(--text-primary);
      border: 1px solid rgba(255, 106, 0, 0.28);
      border-radius: 14px;
      padding: 0.62rem 1rem;
      font-weight: 600;
      font-size: 0.88rem;
      transition: all 0.18s ease;
      backdrop-filter: blur(8px);
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
    }
    .stButton > button:hover {
      border-color: var(--fire);
      color: #fff;
      background: linear-gradient(180deg, rgba(255, 106, 0, 0.18) 0%, rgba(18, 10, 14, 0.95) 100%);
      box-shadow: 0 0 0 1px var(--fire), 0 10px 28px var(--glow);
      transform: translateY(-2px);
    }
    .stButton > button:active { transform: translateY(0); }

    [data-testid="stChatMessage"] {
      background: var(--surface);
      border: 1px solid rgba(255, 255, 255, 0.06);
      border-radius: 20px;
      padding: 0.9rem 1.1rem;
      margin-bottom: 0.7rem;
      backdrop-filter: blur(10px);
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18);
      animation: msg-in 0.35s ease-out;
    }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
      background: linear-gradient(135deg, rgba(255, 106, 0, 0.08) 0%, rgba(18, 10, 14, 0.85) 100%);
      border-color: rgba(255, 106, 0, 0.18);
    }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
      background: linear-gradient(135deg, rgba(255, 192, 58, 0.06) 0%, rgba(18, 10, 14, 0.88) 100%);
      border-color: rgba(255, 192, 58, 0.12);
    }

    [data-testid="stChatMessage"] p { line-height: 1.65; color: var(--text-primary); }

    [data-testid="stChatInput"] {
      border: 1px solid rgba(255, 106, 0, 0.35) !important;
      border-radius: 18px !important;
      background: rgba(12, 8, 10, 0.9) !important;
      backdrop-filter: blur(12px);
      box-shadow: 0 8px 32px rgba(0, 0, 0, 0.25), 0 0 0 1px rgba(255, 106, 0, 0.08);
    }
    [data-testid="stChatInput"]:focus-within {
      border-color: var(--fire) !important;
      box-shadow: 0 8px 32px rgba(255, 61, 14, 0.2), 0 0 0 2px rgba(255, 106, 0, 0.15);
    }
    [data-testid="stChatInput"] textarea {
      font-size: 1rem;
      color: var(--text-primary) !important;
    }

    [data-testid="stSidebar"] label[data-baseweb="checkbox"] {
      background: rgba(255, 106, 0, 0.12) !important;
      border: 1px solid rgba(255, 106, 0, 0.25) !important;
      border-radius: 12px !important;
      padding: 10px 12px !important;
    }

    .source-row {
      display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px;
    }
    .source-pill {
      display: inline-block;
      font-size: 0.72rem; font-weight: 600;
      padding: 5px 12px; border-radius: 999px;
      background: rgba(255, 106, 0, 0.1);
      border: 1px solid rgba(255, 106, 0, 0.22);
      color: var(--fire-bright);
      text-decoration: none;
      transition: all 0.15s ease;
    }
    .source-pill:hover {
      background: rgba(255, 106, 0, 0.2);
      border-color: var(--fire);
      color: #fff;
    }

    [data-testid="stSpinner"] { color: var(--fire-bright) !important; }

    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: rgba(0, 0, 0, 0.2); }
    ::-webkit-scrollbar-thumb {
      background: rgba(255, 106, 0, 0.35);
      border-radius: 999px;
    }
    ::-webkit-scrollbar-thumb:hover { background: rgba(255, 106, 0, 0.55); }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-ring">🔥</div>
          <div class="brand-aa">AA</div>
          <div class="brand-name">ALLU&nbsp;ARJUN</div>
          <div class="brand-tag">Icon Star Universe</div>
        </div>
        <div class="sidebar-section">Settings</div>
        """,
        unsafe_allow_html=True,
    )
    evidence_mode = st.toggle(
        "🔎 Evidence Mode",
        value=True,
        help="Answers only from verified, cited sources — honest abstention otherwise.",
    )
    st.markdown('<div class="sidebar-section">Actions</div>', unsafe_allow_html=True)
    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown(
        """
        <div class="sidebar-foot">
          A fan project · Not affiliated with Allu Arjun<br>
          <span style="color:#FF7A2E;font-weight:700;">Thaggedhe Le</span> 🙏
        </div>
        """,
        unsafe_allow_html=True,
    )

if st.session_state.messages:
    st.markdown(
        """
        <div class="hero-shell">
          <div class="hero-orb orb-one"></div>
          <div class="hero-orb orb-two"></div>
          <div class="hero-panel">
            <div class="hero-badge">✨ Conversation mode</div>
            <div class="hero-title-sm">ALLU&nbsp;AI</div>
            <div class="hero-sub">Continuing your cinematic chat with premium style, grounded answers, and the energy of the Allu Army.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <div class="hero-shell">
          <div class="hero-orb orb-one"></div>
          <div class="hero-orb orb-two"></div>
          <div class="hero-panel">
            <div class="hero-badge">⚡ Live knowledge • evidence-first • cinematic answers</div>
            <div class="hero-title">ALLU&nbsp;AI</div>
            <div class="hero-sub">
              Your <b>Icon Star</b> companion for films, awards, dance, mass moments, and the latest buzz — with elegant answers and a premium experience.
            </div>
            <div class="pill-row">
              <span class="pill">🎬 Filmography</span>
              <span class="pill">🏆 Awards</span>
              <span class="pill">💃 Dance</span>
              <span class="pill">🔥 Pushpa</span>
              <span class="pill">🌐 Live news</span>
            </div>
            <div class="hero-stats">
              <div class="hero-stat"><strong>Live</strong><span>web + RAG answers</span></div>
              <div class="hero-stat"><strong>Evidence</strong><span>cited and grounded</span></div>
              <div class="hero-stat"><strong>Icon</strong><span>allu army energy</span></div>
            </div>
          </div>
        </div>
        <div class="welcome-grid">
          <div class="welcome-card">
            <span class="welcome-icon">🎬</span>
            <div class="welcome-label">Filmography</div>
            <div class="welcome-desc">Hits, classics &amp; career milestones</div>
          </div>
          <div class="welcome-card">
            <span class="welcome-icon">🏆</span>
            <div class="welcome-label">Awards</div>
            <div class="welcome-desc">National Award &amp; industry honors</div>
          </div>
          <div class="welcome-card">
            <span class="welcome-icon">🔥</span>
            <div class="welcome-label">Icon Moments</div>
            <div class="welcome-desc">Dance, style &amp; mass scenes</div>
          </div>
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

st.markdown('<div class="section-label">Try asking about</div>', unsafe_allow_html=True)

prompt = None
for col, (label, question) in zip(st.columns(3) + st.columns(3), SUGGESTIONS):
    if col.button(label, use_container_width=True):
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
        icon = "🌐 " if hit.get("web") else "📖 "
        chips.append(
            f'<a class="source-pill" href="{url}" target="_blank" '
            f'rel="noopener">{icon}{name}</a>'
        )
    if chips:
        st.markdown(
            '<div class="source-row"><span style="font-size:0.72rem;color:#CBB6A9;'
            'font-weight:600;margin-right:4px;">Sources</span>'
            + "".join(chips)
            + "</div>",
            unsafe_allow_html=True,
        )


for message in st.session_state.messages:
    avatar = ASSISTANT_AVATAR if message["role"] == "assistant" else USER_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message.get("evidence"):
            show_sources(message["evidence"])

typed = st.chat_input("Ask about movies, awards, dance, Pushpa, or anything Icon Star...")
if typed:
    prompt = typed

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        pipeline = get_pipeline()
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]
        try:
            with st.spinner("Checking the evidence..."):
                ctx = pipeline.prepare(prompt, history, evidence_mode)
            if ctx.used_web:
                st.caption("🌐 Searched the web for the latest")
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
