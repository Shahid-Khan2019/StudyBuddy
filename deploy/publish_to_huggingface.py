"""
Publish StudyBuddy on Hugging Face Spaces (free CPU hosting).

Before running:
  1. Create a free account at https://huggingface.co/join
  2. Create a token with "Write" access: https://huggingface.co/settings/tokens
  3. Log in once in this terminal:   hf auth login     (paste the token when asked)

Run (from the project folder):   python deploy/publish_to_huggingface.py

What it creates (both PUBLIC, so anyone with the link can use them):
  - Model repo  <you>/studybuddy-qwen2.5-1.5b-gguf  -> holds outputs/studybuddy-q8_0.gguf (1.6 GB upload)
  - Space       <you>/StudyBuddy                   -> the running web app
"""
import os
from huggingface_hub import HfApi

api = HfApi()
user = api.whoami()["name"]
MODEL_REPO = f"{user}/studybuddy-qwen2.5-1.5b-gguf"
SPACE_REPO = f"{user}/StudyBuddy"
GGUF = "outputs/studybuddy-q8_0.gguf"

if not os.path.exists(GGUF):
    raise SystemExit(f"{GGUF} not found. Run this from the project folder.")

# 1) Model repo with the GGUF file
print(f"Uploading model to https://huggingface.co/{MODEL_REPO} (1.6 GB, takes a while) ...")
api.create_repo(MODEL_REPO, repo_type="model", exist_ok=True)
api.upload_file(path_or_fileobj=GGUF, path_in_repo="studybuddy-q8_0.gguf", repo_id=MODEL_REPO,
                commit_message="Add StudyBuddy Qwen2.5-1.5B Q8_0 GGUF")

# 2) Space with the app (Docker: Ollama + Streamlit)
print(f"Creating Space https://huggingface.co/spaces/{SPACE_REPO} ...")
api.create_repo(SPACE_REPO, repo_type="space", space_sdk="docker", exist_ok=True)
api.add_space_variable(SPACE_REPO, "MODEL_REPO", MODEL_REPO)

files = {
    "app.py": "app.py",
    "Modelfile": "Modelfile",
    "requirements.txt": "requirements.txt",
    ".streamlit/config.toml": ".streamlit/config.toml",
    "deploy/huggingface/Dockerfile": "Dockerfile",
    "deploy/huggingface/start.sh": "start.sh",
    "deploy/huggingface/README.md": "README.md",
}
for local, remote in files.items():
    data = open(local, "rb").read()
    if remote in ("start.sh", "Dockerfile"):
        data = data.replace(b"\r\n", b"\n")          # Linux line endings
    api.upload_file(path_or_fileobj=data, path_in_repo=remote, repo_id=SPACE_REPO, repo_type="space")
    print("  uploaded", remote)

print(f"\nDone. Your app is building (about 5-10 minutes):\n  https://huggingface.co/spaces/{SPACE_REPO}")
