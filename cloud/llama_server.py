"""
Runs the StudyBuddy GGUF with the official, precompiled llama.cpp server (no compiling needed).

Used by app.py in cloud mode (Streamlit Community Cloud):
  1. downloads the llama.cpp release for this computer once (about 25 MB),
  2. starts `llama-server` with the model in the background,
  3. streams answers from its OpenAI-style /v1/chat/completions endpoint.

The release contains CPU builds for many processor types and picks the right one itself.
"""
import json
import os
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import requests

LLAMA_CPP_BUILD = "b13361"     # pinned release of https://github.com/ggml-org/llama.cpp
PORT = int(os.getenv("LLAMA_SERVER_PORT", "8081"))
CACHE = Path(os.getenv("STUDYBUDDY_CACHE", str(Path.home() / ".cache" / "studybuddy")))


def _download(url: str, dest: Path) -> None:
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def ensure_server_binary() -> Path:
    """Download and unpack the llama.cpp release once; return the path of llama-server."""
    if sys.platform.startswith("linux"):
        name, exe = f"llama-{LLAMA_CPP_BUILD}-bin-ubuntu-x64.tar.gz", "llama-server"
    elif sys.platform == "win32":
        name, exe = f"llama-{LLAMA_CPP_BUILD}-bin-win-cpu-x64.zip", "llama-server.exe"
    else:
        raise RuntimeError(f"No prebuilt llama.cpp server for {sys.platform}")

    target = CACHE / f"llama-{LLAMA_CPP_BUILD}"
    found = list(target.rglob(exe)) if target.exists() else []
    if found:
        return found[0]

    target.mkdir(parents=True, exist_ok=True)
    archive = CACHE / name
    _download(f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_BUILD}/{name}", archive)
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)
    else:
        with tarfile.open(archive) as t:
            t.extractall(target, filter="data")
    archive.unlink(missing_ok=True)
    server = next(target.rglob(exe))
    server.chmod(0o755)
    return server


def available_cpus() -> int:
    """CPU cores this container may really use.

    os.cpu_count() returns the cores of the whole host machine (often 8-64), but a
    Streamlit Cloud app is limited to about 2. Starting more threads than allowed
    makes them fight over the cores and slows generation down a lot.
    """
    try:                                                   # cgroup v2
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            return max(1, round(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    try:                                                   # cgroup v1
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if quota > 0:
            return max(1, round(quota / period))
    except (OSError, ValueError):
        pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:                                 # Windows
        return os.cpu_count() or 2


def _healthy(base: str) -> bool:
    try:
        return requests.get(f"{base}/health", timeout=2).status_code == 200
    except requests.RequestException:
        return False


def _log_tail(path: Path, lines: int = 15) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def start_server(model_path: str, ctx: int = 2048, threads: int | None = None) -> str:
    """Start llama-server with the model (if it is not already running). Returns its base URL."""
    base = f"http://127.0.0.1:{PORT}"
    if _healthy(base):
        return base

    server = ensure_server_binary()
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(server.parent) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    n = threads or available_cpus()
    cmd = [str(server), "-m", str(model_path), "--host", "127.0.0.1", "--port", str(PORT),
           "-c", str(ctx), "--parallel", "1", "-t", str(n), "-tb", str(n)]
    log_path = CACHE / "llama-server.log"
    log = open(log_path, "ab")
    proc = subprocess.Popen(cmd, env=env, cwd=server.parent, stdout=log, stderr=subprocess.STDOUT)

    for _ in range(300):                      # wait up to 5 minutes for the model to load
        if proc.poll() is not None:
            raise RuntimeError("llama-server stopped while starting:\n" + _log_tail(log_path))
        if _healthy(base):
            _warm_up(base)
            return base
        time.sleep(1)
    raise RuntimeError("llama-server did not become ready in time:\n" + _log_tail(log_path))


def _warm_up(base: str) -> None:
    """One tiny request so the model is in memory before the first real question."""
    try:
        requests.post(f"{base}/v1/chat/completions", timeout=120,
                      json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1})
    except requests.RequestException:
        pass


def stream_chat(base: str, messages: list[dict], temperature: float, max_tokens: int, model: str | None = None):
    """Yield the answer piece by piece from an OpenAI-style streaming endpoint."""
    payload = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens, "stream": True}
    if model:
        payload["model"] = model
    with requests.post(f"{base}/v1/chat/completions", json=payload, stream=True, timeout=(5, 600)) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            choices = json.loads(data).get("choices") or []
            if choices:
                yield choices[0].get("delta", {}).get("content") or ""
