@echo off
REM AgentConnect - start API (port 8000) and dashboard (port 8501) in two windows
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup_windows.bat first.
  exit /b 1
)
start "AgentConnect API" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"
echo Waiting for the API to start (first start downloads the embedding model, ~90 MB)...
timeout /t 8 /nobreak >nul
start "AgentConnect Dashboard" cmd /k ".venv\Scripts\python.exe -m streamlit run frontend\dashboard.py --server.port 8501"
echo.
echo API docs:   http://localhost:8000/docs
echo Dashboard:  http://localhost:8501
echo Seed demo data (in another terminal):  .venv\Scripts\python.exe -m scripts.seed_demo
endlocal
