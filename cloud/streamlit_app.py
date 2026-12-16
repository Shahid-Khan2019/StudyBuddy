"""
Entry point for Streamlit Community Cloud (share.streamlit.io).

In the deploy form, set "Main file path" to:  cloud/streamlit_app.py
Streamlit Cloud installs cloud/requirements.txt and runs this file.

It runs the same app.py, but in "llamacpp" mode: the model is downloaded from
Hugging Face and run with llama-cpp-python, because Ollama cannot run on Streamlit Cloud.
"""
import os
import runpy
from pathlib import Path

os.environ.setdefault("STUDYBUDDY_BACKEND", "llamacpp")
runpy.run_path(str(Path(__file__).resolve().parent.parent / "app.py"), run_name="__main__")
