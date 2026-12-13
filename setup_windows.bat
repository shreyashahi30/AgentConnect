@echo off
REM AgentConnect - one-time setup for Windows 10/11 (no WSL needed)
setlocal
cd /d "%~dp0"

echo [1/5] Creating virtual environment (.venv)...
py -3.13 -m venv .venv 2>nul || python -m venv .venv
if not exist ".venv\Scripts\python.exe" (
  echo ERROR: could not create a virtual environment. Install Python 3.11+ from python.org and tick "Add to PATH".
  exit /b 1
)

echo [2/5] Upgrading pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :setup_failed

echo [3/5] Installing core dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements-core.txt
if errorlevel 1 goto :setup_failed

echo [4/5] Installing semantic embedding model support (sentence-transformers + CPU torch)...
".venv\Scripts\python.exe" -m pip install -r requirements-ml.txt
if errorlevel 1 echo WARNING: ML install failed. The app will use the offline concept_hash embeddings.

echo [5/5] Creating .env and database...
if not exist ".env" copy ".env.example" ".env" >nul
".venv\Scripts\python.exe" -c "import sqlalchemy; print('SQLAlchemy', sqlalchemy.__version__)"
if errorlevel 1 goto :dll_blocked
".venv\Scripts\python.exe" -m backend.init_db
if errorlevel 1 goto :db_failed

echo.
echo Setup complete. Database initialized successfully.
echo Next:
echo   1. (optional) install Ollama from https://ollama.com and run: ollama pull qwen2.5:3b
echo   2. run_windows.bat
endlocal
exit /b 0

:dll_blocked
echo.
echo ERROR: SQLAlchemy could not be imported. Windows Application Control may be blocking a Python extension DLL.
echo Try the troubleshooting steps in README.md, section 17. Do not disable your organization's security policy.
endlocal
exit /b 1

:db_failed
echo.
echo ERROR: Database initialization failed. Review the traceback above.
endlocal
exit /b 1

:setup_failed
echo.
echo ERROR: Dependency installation failed. Review the pip output above.
endlocal
exit /b 1
