@echo off
cd /d %~dp0
if not exist .venv\Scripts\python.exe (
  echo Python venv not found. Create it with Python 3.11-3.13 first.
  pause
  exit /b 1
)
start "" http://127.0.0.1:8000/
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir backend
