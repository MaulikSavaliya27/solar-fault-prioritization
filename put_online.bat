@echo off
rem Double-click to put the website on Hugging Face, or to update it there.
cd /d "%~dp0"
.venv\Scripts\hf auth whoami >nul 2>&1 || .venv\Scripts\hf auth login
.venv\Scripts\python deploy\huggingface\upload.py
pause
