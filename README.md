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
| `deploy/` | Files to host the app for free on Hugging Face Spaces |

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

## Free hosting (Hugging Face Spaces)

GitHub stores the code but cannot run it. The app is hosted on a free **Hugging Face Space**:
a Docker container runs Ollama and Streamlit together on free CPU hardware.

```powershell
pip install -U huggingface_hub
hf auth login
python deploy/publish_to_huggingface.py
```

This uploads the GGUF to a Hugging Face model repo and creates the Space. See `deploy/huggingface/`.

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
