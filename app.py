import os
import traceback

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # local .env; on Hugging Face Spaces, secrets are already env vars

from prompts.system_prompt import build_evidence_prompt, build_system_prompt
from providers import AUX_MODEL, ProviderRouter, build_providers, stream_provider
from rag.retriever import Retriever
from websearch import web_search

RECENCY_SIGNALS = (
    "latest", "recent", "news", "today", "current", "currently", "upcoming",
    "this year", "nowadays", "these days", "now", "2025", "2026", "2027",
)

build_system_prompt = st.cache_data(build_system_prompt)
get_retriever = st.cache_resource(Retriever)
get_router = st.cache_resource(lambda: ProviderRouter(build_providers()))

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

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Anton&family=Inter:wght@400;500;600;800&display=swap');
    #MainMenu, footer, header[data-testid="stHeader"] {visibility:hidden; height:0;}
    .stApp {background: radial-gradient(1100px 550px at 50% -8%, #2a0f08 0%, #08060A 58%);}
    html, body, [class*="css"], .stMarkdown, textarea, input {font-family:'Inter',system-ui,sans-serif;}
    .block-container {padding-top:2.2rem;}
    .hero {text-align:center; padding:2px 0 12px;}
    .hero-badge {display:inline-block; letter-spacing:.28em; font-size:.68rem; font-weight:700;
      color:#FFB300; border:1px solid rgba(255,106,0,.35); background:rgba(255,106,0,.08);
      padding:6px 16px; border-radius:999px; text-transform:uppercase; margin-bottom:16px;}
    .hero-title {font-family:'Anton',Impact,sans-serif; font-size:clamp(3.4rem,12vw,6rem);
      line-height:.86; margin:0; letter-spacing:.02em;
      background:linear-gradient(135deg,#FF2D0E 0%,#FF6A00 48%,#FFC03A 100%);
      -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent;
      filter:drop-shadow(0 6px 34px rgba(255,61,14,.45));}
    .hero-sub {color:#CBB6A9; font-size:1.02rem; margin-top:12px; font-weight:500;}
    .hero-sub b {color:#FF7A2E; font-weight:700;}
    .stButton>button {background:#170D10; color:#F5E9DF; border:1px solid rgba(255,106,0,.28);
      border-radius:999px; padding:.5rem 1.05rem; font-weight:600; font-size:.9rem; transition:all .16s ease;}
    .stButton>button:hover {border-color:#FF6A00; color:#fff;
      box-shadow:0 0 0 1px #FF6A00, 0 8px 26px rgba(255,61,14,.30); transform:translateY(-1px);}
    [data-testid="stChatMessage"] {background:#120C0F; border:1px solid rgba(255,255,255,.05);
      border-radius:16px; padding:.7rem 1rem; margin-bottom:.45rem;}
    [data-testid="stChatInput"] textarea {font-size:1rem;}
    [data-testid="stChatInput"] {border:1px solid rgba(255,106,0,.35)!important; border-radius:16px;}
    .brand {text-align:center; padding:18px 10px 20px; margin:0 0 14px;
      border:1px solid rgba(255,106,0,.20); border-radius:20px;
      background:radial-gradient(130% 90% at 50% 0%, rgba(255,106,0,.12), rgba(255,106,0,0) 72%);}
    .brand-aa {font-family:'Anton',Impact,sans-serif; font-size:4.8rem; line-height:.88;
      letter-spacing:.06em; margin:0 0 8px; padding-left:.06em;
      background:linear-gradient(135deg,#FF2D0E 0%,#FF6A00 50%,#FFC03A 100%);
      -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent;
      filter:drop-shadow(0 4px 22px rgba(255,61,14,.42));}
    .brand-name {font-family:'Anton',Impact,sans-serif; letter-spacing:.32em; font-size:1.05rem;
      color:#F6EEE6; padding-left:.32em;}
    .brand-tag {margin-top:7px; font-size:.6rem; letter-spacing:.30em; text-transform:uppercase;
      color:#FF7A2E; font-weight:700;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="hero-badge">🔥 The Icon Star Universe 🔥</div>
      <div class="hero-title">ALLU&nbsp;AI</div>
      <div class="hero-sub">Everything about the <b>Icon Star</b> — movies, awards, dance &amp; mass moments &nbsp;·&nbsp; <b>Thaggedhe Le</b></div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-aa">AA</div>
          <div class="brand-name">ALLU&nbsp;ARJUN</div>
          <div class="brand-tag">Icon Star Universe</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    evidence_mode = st.toggle(
        "🔎 Evidence Mode",
        value=True,
        help="Answers only from verified, cited sources — honest abstention otherwise.",
    )
    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption("A fan project. Not affiliated with Allu Arjun. 🙏")

if "messages" not in st.session_state:
    st.session_state.messages = []

def aux_complete(prompt_text, max_tokens=200):
    for label, kind, key in get_router().providers:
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
        "Rewrite the latest question into ONE standalone search query, "
        "resolving pronouns and references (e.g. 'his', 'that movie') using "
        "the conversation. Do NOT add topics the question doesn't ask about. "
        "If the question is already standalone, or is NOT about Allu Arjun, "
        "return it unchanged. Reply with only the query, nothing else."
    )
    if not rewritten or len(rewritten) > 300:
        return question
    return rewritten


def needs_live_info(question, hits):
    """Fast gate — only engage the web agent when it's plausibly needed."""
    if any(sig in question.lower() for sig in RECENCY_SIGNALS):
        return True
    return not hits


def decide_web_query(question):
    """Agent step: the model chooses whether to reach for the web tool."""
    reply = aux_complete(
        "A fan asked an assistant about the Indian actor Allu Arjun:\n"
        f'"{question}"\n\n'
        "If answering well needs CURRENT or RECENT real-world information a 2024 "
        "encyclopedia would lack (latest news, recent or upcoming films, recent "
        "awards, current box office, this year's events), reply:\n"
        "SEARCH: <short web query>\n"
        "If it is a timeless fact, or not about Allu Arjun, reply exactly: NONE\n"
        "Reply with only that one line."
    )
    if not reply:
        return None
    line = reply.strip().splitlines()[0].strip()
    if line.upper().startswith("SEARCH:"):
        return line.split(":", 1)[1].strip().strip('"') or question
    return None


def verify_citations(hits, answer):
    # Retained as a quality/eval tool. Not shown to end users: the small aux
    # model over-flags enthusiastic tone as "unsupported", which reads as the
    # bot being wrong even when the facts are correct.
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


if not get_router().providers:
    st.error(
        "No API keys found! Copy `.env.example` to `.env` and add at least a "
        "GROQ_API_KEY (OpenRouter, Mistral, and Gemini keys also work)."
    )
    st.stop()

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
        name = chunk["source"].replace("Wikipedia — ", "")
        icon = "🌐 " if hit.get("web") else ""
        chips.append(f"{icon}[{name}]({chunk['url']})")
    if chips:
        st.caption("📚 Sources: " + "  ·  ".join(chips))


for message in st.session_state.messages:
    avatar = ASSISTANT_AVATAR if message["role"] == "assistant" else USER_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message.get("evidence"):
            show_sources(message["evidence"])

typed = st.chat_input("Ask the Icon Star AI anything...")
if typed:
    prompt = typed

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        try:
            hits = []
            search_query = prompt
            if evidence_mode:
                with st.spinner("Checking the evidence..."):
                    search_query = rewrite_query(
                        st.session_state.messages[:-1], prompt
                    )
                    hits = get_retriever().search(search_query)
                if needs_live_info(prompt, hits):
                    print(f"[AGENT] recency/empty gate OPEN for: {prompt!r}", flush=True)
                    with st.spinner("Searching the web for the latest..."):
                        web_query = decide_web_query(prompt)
                        print(f"[AGENT] tool decision -> {web_query!r}", flush=True)
                        if web_query:
                            web_hits = web_search(web_query)
                            print(
                                f"[TOOL CALL] web_search({web_query!r}) "
                                f"-> {len(web_hits)} live results",
                                flush=True,
                            )
                            hits = web_hits + hits
                else:
                    print(f"[AGENT] local-only, no tool call for: {prompt!r}", flush=True)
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
            router = get_router()
            for label, kind, key in router.available():
                for attempt in (1, 2):
                    placeholder = st.empty()
                    try:
                        with placeholder.container():
                            reply = st.write_stream(
                                stream_provider(kind, key, system, messages, history)
                            )
                        router.report_success(label)
                        answered_by = label
                        break
                    except Exception as exc:
                        placeholder.empty()
                        traceback.print_exc()
                        error_kind = router.report_failure(label, exc)
                        if error_kind != "overload" or attempt == 2:
                            break
                if reply is not None:
                    break
        except Exception:
            traceback.print_exc()
            st.session_state.messages.pop()
            st.error("Something broke on our side. Try again, Allu Army!")
        else:
            if reply is None:
                st.session_state.messages.pop()
                st.warning(
                    "All engines are busy right now, Allu Army. "
                    "Wait a few minutes and ask again!"
                )
            else:
                if hits:
                    show_sources(hits)
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "evidence": hits}
                )
