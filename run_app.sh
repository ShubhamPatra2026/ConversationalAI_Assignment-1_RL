#!/usr/bin/env bash
# Start ServiceMate (Linux / macOS / BITS VDI). Usage: ./run_app.sh [port]
set -e
cd "$(dirname "$0")"
PORT="${1:-8501}"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  . .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
else
  . .venv/bin/activate
fi
[ -f .env ] || cp .env.example .env
streamlit run app.py --server.port "$PORT" --server.headless true --browser.gatherUsageStats false
