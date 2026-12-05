@echo off
cd /d "%~dp0"
set APP_PROFILE=ore
set TILE_MAX_SIDE=5120
set TILE_OVERLAP=0.125
set OOD_THRESHOLD=0.3
start "" cmd /c "timeout /t 4 >/dev/null & start http://127.0.0.1:8000/ore.html"
".venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
