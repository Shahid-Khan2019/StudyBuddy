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

## Host it publicly with Cloudflare

Streamlit is a Python web server, so Cloudflare Pages cannot run this app directly (Pages is primarily for static files and Workers). The simplest setup is a Cloudflare Tunnel to the Streamlit server running on your computer:

1. Install `cloudflared`:

```powershell
winget install --id Cloudflare.cloudflared
cloudflared tunnel login
```

2. Start Ollama and StudyBuddy:

```powershell
ollama serve
streamlit run app.py
```

3. In another terminal, create a temporary public URL:

```powershell
cloudflared tunnel --url http://localhost:8501
```

Cloudflare prints a public `https://...trycloudflare.com` URL. This URL remains active while the tunnel and Streamlit server are running.

For a permanent named domain, create a tunnel from the Cloudflare Zero Trust dashboard, route a hostname to `http://localhost:8501`, configure DNS, and run the generated tunnel command. Protect the public URL with Cloudflare Access if it should not be open to everyone.

## Production alternative

For a more reliable public deployment, install Streamlit and Ollama on a Cloudflare-proxied server or virtual machine, run Ollama as a private localhost service, run Streamlit on port `8501`, and connect a Cloudflare Tunnel to the Streamlit port. The GGUF model must be downloaded or copied onto that server.
