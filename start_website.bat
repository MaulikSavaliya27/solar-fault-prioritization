@echo off
rem Double-click to run the website on this PC. Nothing is sent to the internet. Close this window to stop it.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
.venv\Scripts\python -c "import torch, torchvision, ultralytics, fastapi, uvicorn, multipart" 2>nul
if errorlevel 1 (
  echo First start: installing the packages, this needs the internet once...
  .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  .venv\Scripts\python -m pip install -r requirements-web.txt
)
start "" /min cmd /c "timeout /t 8 >nul & start http://127.0.0.1:7860"
.venv\Scripts\python -m uvicorn webapp.app:app --host 127.0.0.1 --port 7860
pause
