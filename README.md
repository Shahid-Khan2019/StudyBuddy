# StudyBuddy: Fine-tuning Qwen2.5 and deploying it locally

StudyBuddy is a study assistant made by **fine-tuning Qwen2.5-1.5B-Instruct with LoRA** and deploying it
**locally with Ollama**, with a **Streamlit** chat interface. Every study answer has three parts:

```
**Answer:**  a clear explanation in 1-3 sentences
**Example:** one short concrete example
**Tip:**     one useful study tip
```

## Pipeline

```
Open datasets (SciQ, GSM8K, ARC, MMLU)          scripts/collect_questions.py   -> data/seeds.jsonl
        │  questions + known-correct answers
        ▼
Teacher model Qwen2.5-7B (Colab T4 GPU)         notebooks/1_build_dataset.ipynb -> data/train_5k.jsonl
        │  writes StudyBuddy answers, quality check removes wrong ones
        ▼
LoRA fine-tuning of Qwen2.5-1.5B (Unsloth)      notebooks/2_train_qwen_1.5B.ipynb
        │  accuracy measured before/after on 200 held-out questions (data/eval_questions.jsonl)
        ▼
Merge + quantize to GGUF Q8_0                   -> outputs/studybuddy-q8_0.gguf (1.6 GB)
        ▼
Ollama (local API on localhost:11434)  ──►  Streamlit app (app.py)
```

## Project structure

| Path | What it is |
|---|---|
| `app.py` | Streamlit chat app (talks to Ollama) |
| `Modelfile` | Ollama recipe: GGUF file, chat template, system prompt, settings |
| `requirements.txt` | Python packages for the app |
| `scripts/collect_questions.py` | Collects ~10,400 questions with correct answers from open datasets |
| `scripts/rebuild_gguf.py` | Rebuilds the GGUF on a CPU from the saved LoRA adapter (no retraining) |
| `notebooks/1_build_dataset.ipynb` | Colab: teacher model writes the training answers + quality check |
| `notebooks/2_train_qwen_1.5B.ipynb` | Colab: LoRA training, evaluation, GGUF export |
| `data/seed_topics.json` | 31 hand-written example topics |
| `data/seeds.jsonl` | Collected questions + hand-written rows (input of notebook 1) |
| `data/train_5k.jsonl` | Final training set: 4,937 chat rows |
| `data/eval_questions.jsonl` | 200 held-out test questions (never trained on) |
| `outputs/lora_adapter_1.5b/` | The trained LoRA adapter (about 70 MB) |
| `outputs/studybuddy-q8_0.gguf` | Final model for Ollama. Not in Git (too large): it is hosted on Hugging Face |
| `cloud/streamlit_app.py`, `cloud/llama_server.py`, `cloud/requirements.txt`, `packages.txt` | Streamlit Community Cloud version (runs the model with the precompiled llama.cpp server) |
| `start_public_demo.bat` | One-click public demo: starts the app and a Cloudflare Tunnel |
| `deploy/` | Hugging Face upload script and Space setup (Space hosting now needs a paid PRO plan) |

## Run locally (Windows)

1. Install [Ollama](https://ollama.com/download) and Python 3.11+.
2. Put `studybuddy-q8_0.gguf` in `outputs/`, either from the Colab notebook or downloaded from Hugging Face.
3. In the project folder:

```powershell
python -m pip install -r requirements.txt
ollama create studybuddy -f Modelfile
streamlit run app.py
```

Open http://localhost:8501.

Optional settings: `OLLAMA_HOST` (default `http://localhost:11434`) and `OLLAMA_MODEL` (default `studybuddy`).

## Reproduce the training

1. `python scripts/collect_questions.py` creates `data/seeds.jsonl` and `data/eval_questions.jsonl`.
2. Run `notebooks/1_build_dataset.ipynb` in Google Colab (T4 GPU) to get `data/train_5k.jsonl`.
3. Run `notebooks/2_train_qwen_1.5B.ipynb` in Colab to get the LoRA adapter and `studybuddy-q8_0.gguf`.
4. If the GGUF is lost but you have the adapter: `python scripts/rebuild_gguf.py` (runs on a CPU).

## Free hosting on Streamlit Community Cloud

Streamlit Cloud cannot run Ollama, so the cloud version (`cloud/streamlit_app.py`) runs the same `app.py`
in **llamacpp mode**: it downloads the 4-bit model `studybuddy-q4_k_m.gguf` (about 1 GB) from
[Hugging Face](https://huggingface.co/Shahid2019/studybuddy-qwen2.5-1.5b-gguf) and runs it with the official,
precompiled **llama.cpp server** (`cloud/llama_server.py` downloads it, about 25 MB), so nothing has to be compiled.

1. Push this repository to GitHub.
2. Go to https://share.streamlit.io → **Create app** → **Deploy a public app from GitHub**.
3. Choose the repository and branch `main`, and set **Main file path** to `cloud/streamlit_app.py`.
4. Click **Deploy**. The build takes a few minutes; the first visit then downloads the model and the llama.cpp server.

The free plan has about 2.7 GB of memory and shared CPUs, so answers are slower than on a laptop.
Apps go to sleep when nobody uses them for a while; the next visitor wakes them up.

## Free public demo (Cloudflare Tunnel)

GitHub stores the code but cannot run it. For a free public link, the app runs on this laptop and
**Cloudflare Tunnel** gives it a public HTTPS address:

1. Make sure Ollama is running.
2. Double-click `start_public_demo.bat`. Two windows open: the app, and the tunnel.
3. Copy the `https://....trycloudflare.com` link from the tunnel window and share it.

The link works only while the laptop and both windows are running, and it changes each time.
Anyone who has the link can use the app while it is running.

The fine-tuned model itself is public on Hugging Face:
https://huggingface.co/Shahid2019/studybuddy-qwen2.5-1.5b-gguf

(`deploy/huggingface/` holds a Docker setup for a Hugging Face Space. Docker Spaces now need a paid PRO plan,
so it is kept only for reference.)

## Key settings

| Setting | Value |
|---|---|
| Base model | Qwen2.5-1.5B-Instruct |
| Method | LoRA (r = 16, alpha = 32, all attention + MLP layers), Unsloth, train on responses only |
| Data | 4,937 rows, 1 epoch, learning rate 2e-4, effective batch size 16 |
| Export | GGUF Q8_0 (about 1.6 GB) |
| Serving | Ollama with the ChatML template; same system prompt in training and in the app |

## Limitations

- A 1.5B model is small: it can still make factual and arithmetic mistakes.
- Answers on a CPU (laptop or free hosting) take several seconds.
- For questions about specific course material, retrieval (RAG) over the course notes would work better than more fine-tuning.

## Data credits

[SciQ](https://huggingface.co/datasets/allenai/sciq) (CC BY-NC 3.0),
[GSM8K](https://huggingface.co/datasets/openai/gsm8k) (MIT),
[ARC](https://huggingface.co/datasets/allenai/ai2_arc) (CC BY-SA 4.0),
[MMLU](https://huggingface.co/datasets/cais/mmlu) (MIT).
Because SciQ is non-commercial, this project is for educational use.
Base model: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache 2.0).
