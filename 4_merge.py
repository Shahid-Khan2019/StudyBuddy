"""
STEP 4 - Merge the LoRA adapter into the base model.

The adapter is only a "patch". Deployment tools such as Ollama / llama.cpp need ONE
complete model, so we add the adapter weights into the original weights
(W_new = W + B x A x alpha/r) and save the result as a normal Hugging Face model.

Run:  python 4_merge.py
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = "outputs/lora_adapter"
MERGED_DIR = "outputs/merged_model"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
model = PeftModel.from_pretrained(base, ADAPTER_DIR)

merged = model.merge_and_unload()          # bake LoRA into the weights
merged = merged.to(torch.float16)          # halve the file size (about 1 GB)
merged.save_pretrained(MERGED_DIR)
tokenizer.save_pretrained(MERGED_DIR)
print(f"Merged model saved to {MERGED_DIR}")
