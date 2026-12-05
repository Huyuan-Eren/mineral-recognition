@echo off
title Ore Mineral Server
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv not found. Please prepare the Python environment first.
  pause
  exit /b 1
)

netstat -ano | findstr ":8000" | findstr LISTENING >nul
if not errorlevel 1 (
  echo [INFO] Port 8000 is already in use.
  echo [INFO] If it is an old server window, close it and run this script again.
  echo [INFO] Opening http://127.0.0.1:8000/ore.html with the existing server...
  start "" http://127.0.0.1:8000/ore.html
  ping -n 6 127.0.0.1 >nul
  exit /b 0
)

set APP_PROFILE=ore
set TILE_MAX_SIDE=2048
set TILE_OVERLAP=0.125
set OOD_THRESHOLD=0.5

start "" cmd /c "ping -n 6 127.0.0.1 >nul & start http://127.0.0.1:8000/ore.html"

".venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

if errorlevel 1 (
  echo.
  echo [ERROR] Server exited with an error. See the messages above.
  pause
)
