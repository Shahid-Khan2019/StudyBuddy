import html
import json
import os
import re
import sys
from pathlib import Path

import requests
import streamlit as st

# Two ways to run the model:
#   "ollama"   (default, local): the app talks to Ollama on this computer.
#   "llamacpp" (Streamlit Cloud): the app downloads the GGUF from the Hugging Face model repo
#              and runs it with the precompiled llama.cpp server (cloud/llama_server.py).
#              Set by cloud/streamlit_app.py.
BACKEND = os.getenv("STUDYBUDDY_BACKEND", "ollama")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "Shahid2019/studybuddy-qwen2.5-1.5b-gguf")
HF_MODEL_FILE = os.getenv("HF_MODEL_FILE", "studybuddy-q4_k_m.gguf")
DEFAULT_MODEL = HF_MODEL_FILE if BACKEND == "llamacpp" else os.getenv("OLLAMA_MODEL", "studybuddy")
MAX_NEW_TOKENS = 192
if BACKEND == "llamacpp":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "cloud"))   # for llama_server.py
SYSTEM_PROMPT = """You are StudyBuddy, a friendly study tutor. For study questions, keep the answer concise and use exactly these three sections:
**Answer:** a clear explanation in 1-3 sentences.
**Example:** one short concrete example.
**Tip:** one useful study tip.
For greetings or questions about your identity, answer naturally and briefly. Do not invent facts; say when you are unsure."""

# (icon, subject, question) shown as starter cards on an empty chat
SUGGESTIONS = [
    ("🔬", "Science", "Why is the sky blue?"),
    ("➗", "Maths", "Solve 2x + 6 = 14"),
    ("🏛️", "History", "Who built the pyramids of Giza?"),
    ("🧠", "Study skills", "How can I remember facts for exams?"),
]

st.set_page_config(page_title="StudyBuddy · AI study tutor", page_icon="🎓", layout="centered")

# ---------------------------------------------------------------- styles
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{
  --ink:#141a33; --muted:#66708a; --line:#e6e8f2; --card:#ffffff;
  --violet:#5b4bff; --violet-2:#8b5cf6; --sky:#0ea5e9;
  --answer:#5b4bff; --example:#0d9488; --tip:#d97706;
}
html, body, [data-testid="stAppViewContainer"], .stMarkdown, button, textarea, input {
  font-family:'Plus Jakarta Sans', system-ui, sans-serif !important;
}
[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(900px 420px at 100% -10%, #e9e4ff 0%, transparent 60%),
    radial-gradient(700px 380px at -10% 30%, #e0f4ff 0%, transparent 60%),
    #f7f8fc;
  color:var(--ink);
}
[data-testid="stHeader"]{ background:transparent; }
.block-container{ max-width:820px; padding-top:1.6rem; padding-bottom:8rem; }
footer{ visibility:hidden; }

/* hero */
.hero{
  position:relative; overflow:hidden; border-radius:26px; padding:28px 30px 26px;
  background:linear-gradient(135deg,#4f3cf0 0%,#7c4dff 55%,#a855f7 100%);
  color:#fff; box-shadow:0 22px 50px -18px #5b4bff99;
}
.hero::before,.hero::after{ content:""; position:absolute; border-radius:50%; background:#ffffff1f; }
.hero::before{ width:260px; height:260px; right:-70px; top:-110px; }
.hero::after{ width:150px; height:150px; right:120px; bottom:-90px; background:#ffffff14; }
.hero-top{ display:flex; align-items:center; gap:14px; position:relative; z-index:1; }
.hero-logo{ width:52px; height:52px; border-radius:16px; display:grid; place-items:center;
  font-size:27px; background:#ffffff26; border:1px solid #ffffff40; backdrop-filter:blur(4px); }
.hero h1{ margin:0; padding:0; color:#fff; font-size:2rem; font-weight:800; letter-spacing:-.8px; line-height:1.1; }
.hero .sub{ color:#e9e5ff; font-size:.98rem; margin-top:4px; }
.status{ margin-left:auto; display:inline-flex; align-items:center; gap:8px; padding:7px 13px;
  border-radius:999px; background:#ffffff26; border:1px solid #ffffff40; font-size:.8rem; font-weight:600; white-space:nowrap; }
.status .dot{ width:8px; height:8px; border-radius:50%; box-shadow:0 0 0 3px #ffffff30; }
.chips{ display:flex; flex-wrap:wrap; gap:8px; margin-top:20px; position:relative; z-index:1; }
.chip{ padding:6px 12px; border-radius:999px; background:#ffffff1f; border:1px solid #ffffff38;
  font-size:.8rem; font-weight:600; color:#fff; }

/* welcome */
.welcome{ text-align:center; margin:2.1rem 0 1rem; }
.welcome h2{ margin:0; font-size:1.45rem; font-weight:800; color:var(--ink); letter-spacing:-.4px; }
.welcome p{ margin:6px 0 0; color:var(--muted); }
.legend{ display:flex; justify-content:center; gap:18px; margin-top:12px; font-size:.82rem; color:var(--muted); }
.legend span::before{ content:""; display:inline-block; width:9px; height:9px; border-radius:3px; margin-right:6px; vertical-align:0; }
.legend .a::before{ background:var(--answer);} .legend .e::before{ background:var(--example);} .legend .t::before{ background:var(--tip);}

/* starter cards = buttons */
.stButton > button{
  border-radius:16px; border:1px solid var(--line); background:var(--card); color:var(--ink);
  padding:14px 16px; min-height:72px; justify-content:flex-start; text-align:left;
  box-shadow:0 4px 14px #1b25500a; transition:transform .15s ease, box-shadow .15s ease, border-color .15s ease;
}
.stButton > button p{ font-weight:600; font-size:.93rem; }
.stButton > button:hover{ transform:translateY(-2px); border-color:#b9b0ff; color:var(--violet);
  box-shadow:0 12px 26px -10px #5b4bff55; }
.stButton > button:focus:not(:active){ border-color:var(--violet); color:var(--violet); }

/* chat messages */
[data-testid="stChatMessage"]{ background:transparent; padding:.35rem 0; gap:.8rem; }
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"]{
  width:38px; height:38px; border-radius:12px; }
[data-testid="stChatMessageContent"]{ min-width:0; }
.user-bubble{ display:inline-block; max-width:100%; padding:12px 16px; border-radius:18px 18px 18px 6px;
  background:linear-gradient(135deg,#5b4bff,#7c4dff); color:#fff; line-height:1.6;
  box-shadow:0 10px 22px -12px #5b4bffaa; }
.bot-plain{ padding:14px 18px; border-radius:18px; background:var(--card); border:1px solid var(--line);
  box-shadow:0 6px 20px #1b255008; line-height:1.7; }
.sec{ position:relative; padding:13px 16px 13px 18px; margin-bottom:10px; border-radius:16px;
  background:var(--card); border:1px solid var(--line); box-shadow:0 6px 18px #1b255008; line-height:1.65; }
.sec::before{ content:""; position:absolute; left:0; top:12px; bottom:12px; width:4px; border-radius:0 4px 4px 0; background:var(--c); }
.sec .lbl{ display:inline-flex; align-items:center; gap:6px; font-size:.72rem; font-weight:800; letter-spacing:.08em;
  text-transform:uppercase; color:var(--c); margin-bottom:4px; }
.sec .body{ color:#252c45; font-size:.97rem; }
.sec .body code, .bot-plain code{ background:#f1f0ff; color:#4338ca; padding:1px 6px; border-radius:6px; font-size:.88em; }
.sec.answer{ --c:var(--answer); background:linear-gradient(90deg,#f6f4ff,#fff 60%); }
.sec.example{ --c:var(--example); }
.sec.tip{ --c:var(--tip); background:linear-gradient(90deg,#fff8eb,#fff 60%); }

/* chat input */
[data-testid="stBottomBlockContainer"]{ background:linear-gradient(180deg,transparent,#f7f8fc 35%); }
[data-testid="stChatInput"]{ border-radius:18px; border:1px solid #dcdff0; background:#fff;
  box-shadow:0 14px 34px -16px #1b255055; }
[data-testid="stChatInput"]:focus-within{ border-color:var(--violet); box-shadow:0 0 0 4px #5b4bff1f, 0 14px 34px -16px #1b255055; }
[data-testid="stChatInputSubmitButton"]{ background:var(--violet) !important; border-radius:12px !important; }
[data-testid="stChatInputSubmitButton"] svg{ fill:#fff !important; color:#fff !important; }

/* sidebar */
[data-testid="stSidebar"]{ background:#ffffffcc; border-right:1px solid var(--line); }
.side-brand{ display:flex; align-items:center; gap:10px; font-weight:800; font-size:1.1rem; color:var(--ink); margin-bottom:4px; }
.side-brand span{ width:34px; height:34px; border-radius:11px; display:grid; place-items:center;
  background:linear-gradient(135deg,#5b4bff,#a855f7); color:#fff; font-size:17px; }
.steps{ margin:6px 0 0; padding:0; list-style:none; counter-reset:s; }
.steps li{ counter-increment:s; display:flex; gap:10px; margin:9px 0; font-size:.86rem; color:#4a536c; line-height:1.45; }
.steps li::before{ content:counter(s); flex:0 0 22px; height:22px; border-radius:7px; display:grid; place-items:center;
  font-size:.72rem; font-weight:800; color:var(--violet); background:#efedff; }
.side-note{ font-size:.8rem; color:var(--muted); line-height:1.5; }
[data-testid="stSidebar"] .stButton > button{ min-height:0; padding:9px 14px; justify-content:center; }
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------------------------------------------------------- model backends
@st.cache_resource(show_spinner="Starting the StudyBuddy model (the first visit can take a few minutes)...")
def load_cloud_model() -> str:
    """Download the GGUF from Hugging Face once, start llama-server with it, return its URL."""
    from huggingface_hub import hf_hub_download
    import llama_server

    path = hf_hub_download(HF_MODEL_REPO, HF_MODEL_FILE)
    return llama_server.start_server(path)


@st.cache_data(ttl=15, show_spinner=False)
def get_models() -> tuple[list[str], bool]:
    if BACKEND == "llamacpp":
        return [HF_MODEL_FILE], True
    try:
        response = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=2)
        response.raise_for_status()
        names = [item["name"] for item in response.json().get("models", [])]
        return names or [DEFAULT_MODEL], True
    except (requests.RequestException, ValueError):
        return [DEFAULT_MODEL], False


# ---------------------------------------------------------------- answer rendering
SECTION_RE = re.compile(
    r"\*\*\s*Answer\s*:?\s*\*\*\s*:?(?P<answer>.*?)"
    r"\*\*\s*Example\s*:?\s*\*\*\s*:?(?P<example>.*?)"
    r"\*\*\s*Tip\s*:?\s*\*\*\s*:?(?P<tip>.*)",
    re.S | re.I,
)


LATEX = {r"\times": "×", r"\cdot": "·", r"\div": "÷", r"\pm": "±", r"\leq": "≤", r"\geq": "≥",
         r"\neq": "≠", r"\approx": "≈", r"\pi": "π", r"\rightarrow": "→", r"\%": "%"}


def plain_math(text: str) -> str:
    """Turn the model's simple LaTeX, such as \\(2 \\times 4 = 8\\), into readable text."""
    text = re.sub(r"\\[(\[]\s*|\s*\\[)\]]", "", text)        # drop \( \) \[ \]
    text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\sqrt\{([^{}]*)\}", r"√(\1)", text)
    text = re.sub(r"\^\{([^{}]*)\}", r"^\1", text)
    for macro, symbol in LATEX.items():
        text = text.replace(macro, symbol)
    return re.sub(r"\\text\{([^{}]*)\}", r"\1", text)


def mini_md(text: str) -> str:
    """Escape text for HTML, keeping **bold**, *italics*, `code` and line breaks."""
    out = html.escape(plain_math(text.strip()))
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", out)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    return out.replace("\n", "<br>")


def render_assistant(text: str) -> None:
    """Show Answer / Example / Tip as coloured cards; anything else as one plain card."""
    match = SECTION_RE.search(text)
    if not match:
        st.markdown(f"<div class='bot-plain'>{mini_md(text)}</div>", unsafe_allow_html=True)
        return
    cards = [("answer", "💡 Answer"), ("example", "🧪 Example"), ("tip", "⭐ Study tip")]
    st.markdown("".join(
        f"<div class='sec {key}'><div class='lbl'>{label}</div><div class='body'>{mini_md(match[key])}</div></div>"
        for key, label in cards
    ), unsafe_allow_html=True)


def render_user(text: str) -> None:
    st.markdown(f"<div class='user-bubble'>{mini_md(text)}</div>", unsafe_allow_html=True)


AVATARS = {"user": "🙂", "assistant": "🎓"}

# ---------------------------------------------------------------- start-up
if BACKEND == "llamacpp":
    try:
        load_cloud_model()
    except Exception as exc:  # show the reason instead of a blank page
        st.error(f"The model could not be loaded: {exc}")
        st.stop()

models, online = get_models()
if DEFAULT_MODEL not in models:
    models.insert(0, DEFAULT_MODEL)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("<div class='side-brand'><span>🎓</span>StudyBuddy</div>", unsafe_allow_html=True)
    st.caption("A fine-tuned Qwen 2.5 tutor that answers in three short parts.")
    st.markdown("""
    <ol class="steps">
      <li>Type any study question, or tap a starter card.</li>
      <li>StudyBuddy explains it in 1–3 sentences.</li>
      <li>You get one example and one tip to remember it.</li>
    </ol>""", unsafe_allow_html=True)
    st.divider()
    with st.expander("⚙️ Settings", expanded=False):
        model = st.selectbox("Model", models, index=models.index(DEFAULT_MODEL))
        temperature = st.slider("Creativity", 0.0, 1.0, 0.3, 0.05,
                                help="Lower values give more focused, factual answers.")
        context_turns = st.slider("Remember recent turns", 1, 6, 3)
    if st.button("🗑️  New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown(" ")
    if BACKEND == "llamacpp":
        st.markdown("<p class='side-note'>Runs on free cloud CPUs, so an answer can take up to a minute. "
                    "The model is small and can make mistakes: check important facts.</p>", unsafe_allow_html=True)
    else:
        st.markdown("<p class='side-note'>Running locally with Ollama. Your questions stay on this computer.</p>",
                    unsafe_allow_html=True)

# ---------------------------------------------------------------- header
dot = "#4ade80" if online else "#fca5a5"
if BACKEND == "llamacpp":
    status = "Online"
else:
    status = "Ready" if online else "Ollama offline"
st.markdown(f"""
<div class="hero">
  <div class="hero-top">
    <div class="hero-logo">🎓</div>
    <div><h1>StudyBuddy</h1><div class="sub">Your friendly AI study partner</div></div>
    <div class="status"><span class="dot" style="background:{dot}"></span>{status}</div>
  </div>
  <div class="chips">
    <span class="chip">🧠 Qwen 2.5 · 1.5B fine-tuned</span>
    <span class="chip">📚 Trained on 4,937 tutor answers</span>
    <span class="chip">💻 Runs without a GPU</span>
  </div>
</div>
""", unsafe_allow_html=True)

if not online:
    st.warning("Ollama is not reachable. Start Ollama and make sure the `studybuddy` model is installed.", icon="⚠️")

prompt = st.chat_input("Ask StudyBuddy anything you are learning…")   # always pinned to the bottom
if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

# ---------------------------------------------------------------- empty state
if not st.session_state.messages and not prompt:
    st.markdown("""
    <div class="welcome">
      <h2>What would you like to learn today?</h2>
      <p>Every answer comes in three parts:</p>
      <div class="legend"><span class="a">Answer</span><span class="e">Example</span><span class="t">Study tip</span></div>
    </div>""", unsafe_allow_html=True)
    for row in (SUGGESTIONS[:2], SUGGESTIONS[2:]):
        for column, (icon, subject, question) in zip(st.columns(2), row):
            with column:
                if st.button(f"{icon}  **{subject}**  \n{question}", key=f"suggest_{subject}", use_container_width=True):
                    st.session_state.pending_prompt = question
                    st.rerun()

# ---------------------------------------------------------------- conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        (render_assistant if message["role"] == "assistant" else render_user)(message["content"])

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=AVATARS["user"]):
        render_user(prompt)

    history = st.session_state.messages[-(context_turns * 2):]
    chat = [{"role": "system", "content": SYSTEM_PROMPT}, *history]

    def stream_ollama():
        payload = {
            "model": model,
            "messages": chat,
            "stream": True,
            "keep_alive": "30m",
            "options": {"temperature": temperature, "num_predict": MAX_NEW_TOKENS, "num_ctx": 2048},
        }
        with requests.post(f"{OLLAMA_HOST}/api/chat", json=payload, stream=True, timeout=(3, 180)) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                yield chunk.get("message", {}).get("content", "")

    def stream_cloud():
        import llama_server   # on sys.path after load_cloud_model()
        yield from llama_server.stream_chat(load_cloud_model(), chat, temperature, MAX_NEW_TOKENS)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        output = st.empty()
        output.markdown("<div class='bot-plain'>✍️ <i>Thinking…</i></div>", unsafe_allow_html=True)
        answer = ""
        try:
            for piece in (stream_cloud() if BACKEND == "llamacpp" else stream_ollama()):
                answer += piece
                # Redraw only every few words: fewer page updates keeps streaming smooth.
                if len(answer) % 48 < 8:
                    output.markdown(f"<div class='bot-plain'>{mini_md(answer)} ▌</div>", unsafe_allow_html=True)
            answer = answer or "I couldn't produce an answer. Please try asking another way."
        except Exception as exc:
            answer = f"**Could not generate a response.**\n\n{exc}"
        with output.container():
            render_assistant(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
