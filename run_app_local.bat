@echo off
REM Start ServiceMate on the LOCAL Ollama model (set up once with scripts\local_llm.bat).
REM Leaves .env unchanged: these settings apply to this start only.   Usage: run_app_local.bat [port]
cd /d %~dp0
set SM_PROVIDER=openai_compat
set SM_BASE_URL=http://localhost:11434/v1
if "%SM_LOCAL_MODEL%"=="" (set SM_MODEL=servicemate-local) else (set SM_MODEL=%SM_LOCAL_MODEL%)
set SM_OLLAMA_MODEL=%SM_MODEL%
set SM_API_KEY=ollama
curl -s -o nul http://localhost:11434/api/tags
if errorlevel 1 (
  echo Starting the Ollama server...
  start "" /b ollama serve
  timeout /t 5 >nul
)
call run_app.bat %*
