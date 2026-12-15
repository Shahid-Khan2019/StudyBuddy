"""
STEP 2 - Fine-tune Qwen with LoRA on the CPU.

Run:   python 2_train.py            (full training)
       python 2_train.py --smoke    (2 steps only, to check everything works)
"""
import os
import sys
import time
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"   # 0.5 billion parameters
ADAPTER_DIR = "outputs/lora_adapter"
SMOKE_TEST = "--smoke" in sys.argv

# Use every CPU core.
torch.set_num_threads(os.cpu_count())
torch.manual_seed(42)

# 1) Load tokenizer + model. On CPU we use float32 (CPUs are slow/unsupported with float16).
print(f"Loading {BASE_MODEL} ... (first run downloads about 1 GB)")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)

# 2) Load the dataset we created in step 1.
dataset = load_dataset("json", data_files="data/train.jsonl", split="train")
print(f"Training examples: {len(dataset)}")

# 3) LoRA configuration.
#    r           = rank = size of the small adapter matrices (bigger = more capacity, slower)
#    lora_alpha  = scaling factor for the adapter (common rule: 2 x r)
#    target_modules = which layers of the transformer get an adapter
#                     (attention: q,k,v,o  and feed-forward MLP: gate,up,down)
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)

# 4) Training settings (hyperparameters).
training_args = SFTConfig(
    output_dir="outputs/checkpoints",
    num_train_epochs=3,                 # each example is seen 3 times
    per_device_train_batch_size=2,      # 2 examples per forward pass
    gradient_accumulation_steps=2,      # -> effective batch size 2 x 2 = 4
    learning_rate=2e-4,                 # typical for LoRA
    lr_scheduler_type="cosine",
    warmup_steps=3,
    max_length=512,                     # max tokens per example
    logging_steps=1,                    # print the loss every step
    save_strategy="no",                 # we save the adapter ourselves at the end
    report_to="none",
    use_cpu=True,
    max_steps=2 if SMOKE_TEST else -1,
)

# 5) The trainer applies Qwen's chat template to each "messages" row,
#    tokenizes it, wraps the model with LoRA and runs the training loop.
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)

trainer.model.print_trainable_parameters()   # shows how few weights LoRA trains

start = time.time()
trainer.train()
print(f"Training took {(time.time() - start) / 60:.1f} minutes")

# 6) Save ONLY the LoRA adapter (a few MB), not the whole model.
trainer.model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
print(f"LoRA adapter saved to {ADAPTER_DIR}")
