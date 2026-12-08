@echo off
REM Set up a LOCAL open-weight model with Ollama for ServiceMate on Windows (no API key, no cost).
REM   scripts\local_llm.bat                 qwen2.5:3b  (~2 GB download, needs ~4 GB free RAM)
REM   scripts\local_llm.bat qwen2.5:1.5b    smaller / faster, lower quality
REM Then start the app on it with:  run_app_local.bat
setlocal
cd /d %~dp0..
set BASE=%1
if "%BASE%"=="" set BASE=qwen2.5:3b
set NAME=servicemate-local

where ollama >nul 2>nul
if errorlevel 1 (
  echo Ollama is not installed. Install it from https://ollama.com/download and run this again.
  exit /b 1
)
curl -s -o nul http://localhost:11434/api/tags
if errorlevel 1 (
  echo Starting the Ollama server...
  start "" /b ollama serve
  timeout /t 5 >nul
)
echo Downloading %BASE% (once; this can take a few minutes)...
ollama pull %BASE% || exit /b 1
REM ServiceMate prompts need more than Ollama's default context window
(echo FROM %BASE%& echo PARAMETER num_ctx 8192) > "%TEMP%\servicemate.Modelfile"
ollama create %NAME% -f "%TEMP%\servicemate.Modelfile" || exit /b 1
echo %BASE%> .local_model_base

echo Test request (the first one loads the model and is slow)...
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
set SM_PROVIDER=openai_compat
set SM_BASE_URL=http://localhost:11434/v1
set SM_MODEL=%NAME%
set SM_API_KEY=ollama
python -c "import time;from servicemate.config import get_settings;from servicemate.llm import make_client;c=make_client(get_settings());t=time.perf_counter();r=c.chat([{'role':'system','content':'Reply only with JSON.'},{'role':'user','content':'Extract {intent, title, branch}: Reserve Monsoon Tales at North'}],purpose='local_check',max_tokens=200,json_mode=True);print('ok' if r.ok else 'FAILED', round(time.perf_counter()-t,1),'s', r.text[:200] or r.error)"
echo.
echo Done. Start the app on the local model with:  run_app_local.bat
endlocal
