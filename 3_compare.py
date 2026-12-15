"""
STEP 3 - Test: compare the ORIGINAL Qwen with the FINE-TUNED Qwen.

We load the base model once, attach the LoRA adapter, and answer each question twice:
  - with the adapter switched OFF  -> original behaviour
  - with the adapter switched ON   -> fine-tuned behaviour
This side-by-side output is the best proof to show your professor.

Run:  python 3_compare.py
      python 3_compare.py "Your own question here"
"""
import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = "outputs/lora_adapter"

torch.set_num_threads(os.cpu_count())
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
model = PeftModel.from_pretrained(base, ADAPTER_DIR)
model.eval()

# Questions NOT in the training data, to test that the model generalises the style.
questions = sys.argv[1:] or [
    "Who are you?",
    "What is a decision tree?",
    "What is the water cycle?",
]

def ask(question):
    messages = [{"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=150, do_sample=False)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

for q in questions:
    print("=" * 70)
    print("QUESTION:", q)
    with model.disable_adapter():
        print("\n--- ORIGINAL Qwen ---\n" + ask(q))
    print("\n--- FINE-TUNED (StudyBuddy) ---\n" + ask(q))
print("=" * 70)
