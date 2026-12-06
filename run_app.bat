@echo off
REM Start ServiceMate on Windows. Usage: run_app.bat [port]
cd /d %~dp0
set PORT=%1
if "%PORT%"=="" set PORT=8501
if not exist .venv (
  python -m venv .venv
  call .venv\Scripts\activate.bat
  python -m pip install --upgrade pip
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate.bat
)
if not exist .env copy .env.example .env
streamlit run app.py --server.port %PORT% --browser.gatherUsageStats false
