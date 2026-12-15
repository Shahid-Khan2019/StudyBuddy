# StudyBuddy

A friendly Streamlit frontend for the fine-tuned Qwen 2.5 StudyBuddy model running locally through Ollama.

## Run locally

1. Activate the Python environment and install frontend dependencies:

```powershell
python -m pip install -r requirements.txt
```

2. Make sure Ollama is installed and the model exists:

```powershell
ollama create studybuddy -f Modelfile
```

If you change the model instructions or generation defaults in `Modelfile`, rerun the `ollama create` command to rebuild the Ollama model. Ollama normally runs in the background on Windows; if it is already running, do not start a second `ollama serve` process.

Start the frontend in the project directory:

```powershell
streamlit run app.py
```

Open the URL printed by Streamlit, usually `http://localhost:8501`.

The frontend keeps the model loaded for 30 minutes after a request, limits generations to keep answers snappy, and uses a short context window. The first request after a full Ollama restart can still take longer while the model loads into memory.

## Optional configuration

Set environment variables before starting Streamlit:

```powershell
$env:OLLAMA_HOST = "http://localhost:11434"
$env:OLLAMA_MODEL = "studybuddy"
```

To use a remote Ollama instance, set `OLLAMA_HOST` to its reachable URL. Keep Ollama authenticated when exposing it beyond `localhost`.

## Publish the code on GitHub

This repository contains the frontend source, training scripts, and generated data. Before publishing, remove private information and consider that the `.gitignore` excludes the GGUF model, merged model, and checkpoints.

```powershell
git init
git add .
git commit -m "Add StudyBuddy Streamlit frontend"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

## Publish updates to GitHub

GitHub stores the source code; it does not run the Streamlit app. After changing files, commit and push them to the repository:

```powershell
git add .
git commit -m "Describe your change"
git push
```

The GGUF model is excluded by `.gitignore`; do not commit secrets or access tokens.

## Make the app public with Cloudflare for free

Cloudflare Pages does not run this Python Streamlit server directly. For a free demo, run Streamlit and Ollama on your computer and use Cloudflare Tunnel as a public HTTPS route to Streamlit. This is not an automatic GitHub deployment: your computer, Ollama, Streamlit, and the tunnel must all remain running. A temporary `trycloudflare.com` URL changes when you restart the tunnel.

1. Install Cloudflare Tunnel (`cloudflared`) on Windows:

```powershell
winget install --id Cloudflare.cloudflared
```

2. Start the already-installed Ollama model and the app. Ollama normally runs as a background service on Windows; avoid starting a second `ollama serve` if it is already running.

```powershell
streamlit run app.py
```

3. Open a second terminal and start a temporary public tunnel:

```powershell
cloudflared tunnel --url http://localhost:8501
```

4. Open the `https://...trycloudflare.com` address printed by `cloudflared`. Keep both terminals/services running. Stop the tunnel with `Ctrl+C` when the demo ends.

Protect a public demo with Cloudflare Access or another authentication layer. Without access controls, anyone who discovers the URL may be able to submit prompts and use your computer's resources. For a permanent hostname, configure a named Tunnel and DNS route in Cloudflare; a domain name may have a separate cost.

### Hosting from GitHub instead

Streamlit Community Cloud can deploy a Streamlit app from a GitHub repository, but the deployed app cannot use `http://localhost:11434` on your computer. The Ollama model would need to run on a separate, always-available inference host that the app can reach securely. A free public Streamlit host may also have limited memory and may not be suitable for running the model itself.
