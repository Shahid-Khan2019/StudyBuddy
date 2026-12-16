"""
Rebuild the GGUF on the laptop from the saved LoRA adapter.

Use this when Colab lost the GGUF but you still have lora_adapter_1.5b.zip.
No GPU and no retraining needed: merging and converting only need the CPU.

What it does:
  1. Unzips the adapter (the result of your 2-hour training).
  2. Downloads the base model Qwen2.5-1.5B-Instruct (about 3 GB, first time only).
  3. Merges the adapter into the base model -> outputs/merged_model_1.5b
  4. Converts it to GGUF with llama.cpp and quantizes to 8-bit -> outputs/studybuddy-q8_0.gguf
     (the old 0.5B file is kept as outputs/studybuddy-0.5b-q8_0.gguf)

Run (from the project folder):  python scripts/rebuild_gguf.py
Then: ollama create studybuddy -f Modelfile
"""
import os
import shutil
import subprocess
import sys
import zipfile
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

ZIP = os.path.expanduser(r"~\Downloads\lora_adapter_1.5b.zip")
# Always the 1.5B adapter. (outputs/lora_adapter is the OLD 0.5B adapter - do not use it here.)
ADAPTER_DIR = "outputs/lora_adapter_1.5b"
BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct"     # fallback only
MERGED_DIR = "outputs/merged_model_1.5b"
GGUF = "outputs/studybuddy-q8_0.gguf"

# 1) Unzip the adapter if needed (the zip contains a folder called lora_adapter_1.5b)
if not os.path.exists(os.path.join(ADAPTER_DIR, "adapter_model.safetensors")):
    if not os.path.exists(ZIP):
        raise FileNotFoundError(f"Could not find the 1.5B adapter zip: {ZIP}")
    with zipfile.ZipFile(ZIP) as z:
        z.extractall("outputs")
print("Adapter ready:", ADAPTER_DIR)

# Safety check: refuse to continue if this is not a 1.5B adapter.
with open(os.path.join(ADAPTER_DIR, "adapter_config.json"), encoding="utf-8") as f:
    adapter_base = json.load(f).get("base_model_name_or_path", "")
if "1.5B" not in adapter_base:
    raise SystemExit(f"Adapter in {ADAPTER_DIR} was trained on '{adapter_base}', not a 1.5B model. Stopping.")

# 2) + 3) Load base model, apply adapter, merge, save
if not os.path.exists(os.path.join(MERGED_DIR, "config.json")):
    adapter_config = os.path.join(ADAPTER_DIR, "adapter_config.json")
    if os.path.exists(adapter_config):
        with open(adapter_config, "r", encoding="utf-8") as f:
            configured_base = json.load(f).get("base_model_name_or_path")
        if configured_base:
            BASE_MODEL = configured_base

    print(f"Loading base model: {BASE_MODEL} (downloads about 3 GB the first time) ...")
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    print("Merging LoRA into the base weights ...")
    merged = model.merge_and_unload()
    merged.save_pretrained(MERGED_DIR)
    tokenizer.save_pretrained(MERGED_DIR)
    del base, model, merged
print("Merged model:", MERGED_DIR)

# 4) Convert to GGUF with llama.cpp
if not os.path.exists("llama.cpp/convert_hf_to_gguf.py"):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp"], check=True)
if os.path.exists(GGUF) and not os.path.exists("outputs/studybuddy-0.5b-q8_0.gguf"):
    shutil.move(GGUF, "outputs/studybuddy-0.5b-q8_0.gguf")      # keep the old model as a backup
subprocess.run([sys.executable, "llama.cpp/convert_hf_to_gguf.py", MERGED_DIR,
                "--outfile", GGUF, "--outtype", "q8_0"], check=True)
print(f"\nDone: {GGUF} ({os.path.getsize(GGUF) / 1e9:.2f} GB)")
print("Next: ollama create studybuddy -f Modelfile")
