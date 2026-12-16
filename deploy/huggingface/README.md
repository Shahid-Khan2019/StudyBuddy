---
title: StudyBuddy
emoji: 🎓
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Qwen2.5-1.5B fine-tuned with LoRA as a study tutor
---

# StudyBuddy

A study assistant made by fine-tuning **Qwen2.5-1.5B-Instruct** with LoRA (Unsloth) on about 5,000 checked
study questions, quantized to GGUF (Q8_0) and served with **Ollama** behind a **Streamlit** interface.

Runs on the free Hugging Face CPU hardware, so answers take a little while to appear.
The model is small and can make mistakes: check important facts.
