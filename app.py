import json
import os
import threading

import requests
import streamlit as st

# Two ways to run the model:
#   "ollama"   (default, local): the app talks to Ollama on this computer.
#   "llamacpp" (Streamlit Cloud): the app loads the GGUF itself with llama-cpp-python,
#              downloading it from the Hugging Face model repo. Set by cloud/streamlit_app.py.
BACKEND = os.getenv("STUDYBUDDY_BACKEND", "ollama")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "Shahid2019/studybuddy-qwen2.5-1.5b-gguf")
HF_MODEL_FILE = os.getenv("HF_MODEL_FILE", "studybuddy-q4_k_m.gguf")
DEFAULT_MODEL = HF_MODEL_FILE if BACKEND == "llamacpp" else os.getenv("OLLAMA_MODEL", "studybuddy")
MAX_NEW_TOKENS = 192
SYSTEM_PROMPT = """You are StudyBuddy, a friendly study tutor. For study questions, keep the answer concise and use exactly these three sections:
**Answer:** a clear explanation in 1-3 sentences.
**Example:** one short concrete example.
**Tip:** one useful study tip.
For greetings or questions about your identity, answer naturally and briefly. Do not invent facts; say when you are unsure."""
SUGGESTIONS = [
    "Explain photosynthesis simply",
    "What is a neural network?",
    "Give me a study tip for exams",
]

st.set_page_config(page_title="StudyBuddy | Learn something new", page_icon="🎓", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#18233b; --muted:#71809a; --violet:#6657e8; --line:#e7eaf3; }
[data-testid="stAppViewContainer"] {
  background: radial-gradient(ellipse at 82% 0%, #eeeaff 0%, transparent 33%),
              radial-gradient(ellipse at 0% 40%, #e8f7ff 0%, transparent 28%), #f8f9fd;
  color:var(--ink); font-family:'DM Sans',sans-serif;
}
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1020px; padding-top:2rem; padding-bottom:7rem; }
.study-header { display:flex; align-items:center; gap:15px; }
.study-logo { display:grid; place-items:center; width:54px; height:54px; border-radius:18px;
  background:linear-gradient(145deg,#7668f1,#4c3dc4); color:white; font-size:26px;
  box-shadow:0 12px 28px #6555df35; }
.study-title { font-family:'Manrope',sans-serif; margin:0; color:#202541; font-size:2rem; font-weight:800; letter-spacing:-1px; }
.study-subtitle { color:var(--muted); font-size:.96rem; margin-top:3px; }
.status-pill { display:inline-flex; align-items:center; gap:8px; padding:8px 13px;
  margin-top:8px; background:#fff; border:1px solid var(--line); border-radius:999px;
  box-shadow:0 3px 12px #25365a08; color:#53617b; font-size:.82rem; white-space:nowrap; }
.status-dot { width:8px; height:8px; border-radius:50%; }
.welcome-card { margin:2rem 0 1.15rem; padding:25px 27px; border-radius:22px;
  background:linear-gradient(120deg,#fff 5%,#f2efff 100%); border:1px solid #e8e4ff;
  box-shadow:0 12px 34px #39476d0a; }
.welcome-card h2 { font-family:'Manrope',sans-serif; font-size:1.35rem; margin:0 0 6px; color:#262747; }
.welcome-card p { margin:0; color:#707995; }
[data-testid="stChatMessage"] { border:1px solid #e9ebf3; border-radius:19px; padding:1rem 1.1rem; background:#fff; box-shadow:0 6px 20px #26365a08; }
[data-testid="stChatMessage"] p { line-height:1.7; }
[data-testid="stChatInput"] { border-radius:18px; }
[data-testid="stChatInput"] textarea { border-radius:16px !important; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#f1efff,#f8faff 65%,#f3f8ff); border-right:1px solid #e7eaf4; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-family:'Manrope',sans-serif; }
.stButton > button { border-radius:13px; border-color:#e4e6f0; color:#414866; background:#fff; transition:all .15s ease; }
.stButton > button:hover { border-color:#a9a0f4; color:#5144ca; box-shadow:0 6px 16px #6555df18; }
[data-testid="stCaptionContainer"] { color:#7a849b; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []


@st.cache_resource(show_spinner="Loading the StudyBuddy model (the first visit can take a few minutes)...")
def load_cloud_model():
    """Download the GGUF from Hugging Face once and keep it in memory for all visitors."""
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama

    path = hf_hub_download(HF_MODEL_REPO, HF_MODEL_FILE)
    llm = Llama(model_path=path, n_ctx=2048, n_threads=os.cpu_count() or 2,
                chat_format="chatml", verbose=False)
    return llm, threading.Lock()   # one answer at a time: the model object is not thread-safe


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


if BACKEND == "llamacpp":
    try:
        load_cloud_model()
    except Exception as exc:  # show the reason instead of a blank page
        st.error(f"The model could not be loaded: {exc}")
        st.stop()

models, ollama_online = get_models()
if DEFAULT_MODEL not in models:
    models.insert(0, DEFAULT_MODEL)

with st.sidebar:
    st.markdown("## ✦ Your study space")
    st.caption("A little progress, every day.")
    model = st.selectbox("Model", models, index=models.index(DEFAULT_MODEL))
    temperature = st.slider("Creativity", 0.0, 1.0, 0.3, 0.05, help="Lower values are usually faster and more focused.")
    context_turns = st.slider("Remember recent turns", 1, 6, 3)
    st.divider()
    status_color = "#20b879" if ollama_online else "#ed7a72"
    if BACKEND == "llamacpp":
        status_text = "Model running in the cloud"
    else:
        status_text = "Model service connected" if ollama_online else "Ollama not detected"
    st.markdown(f'<div class="status-pill"><span class="status-dot" style="background:{status_color}"></span>{status_text}</div>', unsafe_allow_html=True)
    st.markdown(" ")
    if BACKEND == "llamacpp":
        st.caption("Runs on free cloud CPUs, so answers can take up to a minute. The model is small and can make mistakes.")
    else:
        st.caption("Your questions are sent to the Ollama server configured for this app.")
    if st.button("Clear this chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

left, right = st.columns([5, 1.35], vertical_alignment="center")
with left:
    st.markdown("""
    <div class="study-header">
      <div class="study-logo">🎓</div>
      <div><h1 class="study-title">StudyBuddy</h1>
      <div class="study-subtitle">Your curious, always-ready study partner.</div></div>
    </div>
    """, unsafe_allow_html=True)
with right:
    color = "#20b879" if ollama_online else "#ed7a72"
    label = "Ready to learn" if ollama_online else "Service offline"
    st.markdown(f'<div class="status-pill"><span class="status-dot" style="background:{color}"></span>{label}</div>', unsafe_allow_html=True)

if not ollama_online:
    st.warning("Ollama is not reachable. Start Ollama and make sure the `studybuddy` model is installed.", icon="⚠️")

if not st.session_state.messages:
    st.markdown("<div class='welcome-card'><h2>What would you like to understand today?</h2><p>Get a clear answer, a simple example, and a tip to help it stick.</p></div>", unsafe_allow_html=True)
    suggestion_cols = st.columns(len(SUGGESTIONS))
    for index, (column, suggestion) in enumerate(zip(suggestion_cols, SUGGESTIONS)):
        with column:
            if st.button(suggestion, key=f"suggestion_{index}", use_container_width=True):
                st.session_state.pending_prompt = suggestion
                st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask anything you are learning...")
if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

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
        llm, lock = load_cloud_model()
        with lock:
            for chunk in llm.create_chat_completion(messages=chat, temperature=temperature,
                                                    max_tokens=MAX_NEW_TOKENS, stream=True):
                yield chunk["choices"][0]["delta"].get("content", "") or ""

    with st.chat_message("assistant"):
        output = st.empty()
        answer = ""
        try:
            for piece in (stream_cloud() if BACKEND == "llamacpp" else stream_ollama()):
                answer += piece
                # Reducing UI refresh frequency prevents Streamlit rerender overhead while streaming.
                if len(answer) % 48 < 8:
                    output.markdown(answer + "▌")
            output.markdown(answer or "I couldn't produce an answer. Please try asking another way.")
        except Exception as exc:
            answer = f"**Could not generate a response.**\n\n{exc}"
            output.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
