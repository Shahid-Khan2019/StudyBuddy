#!/bin/bash
# Runs when the Hugging Face Space starts.
set -e

# 1) Download the fine-tuned GGUF from the Hugging Face model repo (set as a Space variable)
mkdir -p outputs
if [ ! -f outputs/studybuddy-q8_0.gguf ]; then
  echo "Downloading model from ${MODEL_REPO} ..."
  python -c "from huggingface_hub import hf_hub_download; hf_hub_download('${MODEL_REPO}', 'studybuddy-q8_0.gguf', local_dir='outputs')"
fi

# 2) Start Ollama and wait until it is ready
ollama serve &
until curl -s http://127.0.0.1:11434/api/tags > /dev/null; do sleep 1; done

# 3) Build the studybuddy model from the same Modelfile used locally
ollama create studybuddy -f Modelfile

# 4) Start the Streamlit app on the port Hugging Face expects
exec streamlit run app.py --server.port 7860 --server.address 0.0.0.0
