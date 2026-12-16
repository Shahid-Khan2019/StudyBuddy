@echo off
REM ==========================================================
REM  StudyBuddy public demo: Streamlit app + Cloudflare Tunnel
REM  Double-click this file. Two windows open:
REM    1) the Streamlit app (http://localhost:8501)
REM    2) the tunnel: look for the https://....trycloudflare.com link
REM  Share that link. Close both windows to stop the demo.
REM  Ollama must be running (it normally starts with Windows).
REM ==========================================================
cd /d "%~dp0"

start "StudyBuddy app" cmd /k ""C:\Users\hp\.venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --server.headless true"

REM give Streamlit a few seconds to start
timeout /t 8 /nobreak >nul

start "StudyBuddy public link" cmd /k ""C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --no-autoupdate --url http://localhost:8501"
