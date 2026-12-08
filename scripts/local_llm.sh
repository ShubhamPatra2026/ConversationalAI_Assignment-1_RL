#!/usr/bin/env bash
# Set up a LOCAL open-weight model with Ollama for ServiceMate (VDI / Linux / macOS / Git Bash).
# No API key, no cost, works offline once the model is downloaded.
#
#   ./scripts/local_llm.sh                 # qwen2.5:3b  (~2 GB download, needs ~4 GB free RAM)
#   ./scripts/local_llm.sh qwen2.5:1.5b    # smaller and faster on a weak VDI (~1 GB), lower quality
#
# Then start the app on the local model:   ./run_app_local.sh
#
# What it does: checks Ollama, downloads the base model once, creates the model "servicemate-local"
# with an 8k context window (Ollama's default context is too small for ServiceMate's prompts, which
# are fitted to a 3,000-token budget plus the reply), and sends one test request.
set -e
BASE="${1:-qwen2.5:3b}"
NAME="servicemate-local"
cd "$(dirname "$0")/.."

if ! command -v ollama >/dev/null 2>&1; then
  cat <<'EOF'
Ollama is not installed (or not on PATH).
  * Windows / macOS: install it from https://ollama.com/download, then run this script again.
  * Linux with sudo:  follow the Linux instructions on https://ollama.com/download
  * Linux VDI without sudo: download the Linux release archive from the Ollama GitHub releases page
    on a machine with internet, unpack it in your home folder, add its bin/ folder to PATH, start
    `ollama serve &`, and copy the model with `ollama pull` (needs internet) - or ask the lab admin.
If Ollama cannot be installed on the VDI, keep SM_PROVIDER=mock there (fully offline) and use the
Google AI Studio key for the real-model runs.
EOF
  exit 1
fi

# start the server if it is not running yet
if ! curl -s -o /dev/null http://localhost:11434/api/tags; then
  echo "Starting the Ollama server in the background..."
  (ollama serve > /tmp/ollama_serve.log 2>&1 &)
  for i in $(seq 1 30); do curl -s -o /dev/null http://localhost:11434/api/tags && break; sleep 1; done
fi

echo "Downloading $BASE (once; this can take a few minutes)..."
ollama pull "$BASE"

MF="$(mktemp)"
printf 'FROM %s\nPARAMETER num_ctx 8192\n' "$BASE" > "$MF"
ollama create "$NAME" -f "$MF"
rm -f "$MF"
printf '%s\n' "$BASE" > .local_model_base        # remembered for the README / report (not secret)

echo "Test request (the first one loads the model into memory and is slow)..."
PY="${PYTHON:-python3}"; command -v "$PY" >/dev/null || PY=python
SM_PROVIDER=openai_compat SM_BASE_URL=http://localhost:11434/v1 SM_MODEL="$NAME" SM_API_KEY=ollama \
"$PY" - <<'EOF'
import time
from servicemate.config import get_settings
from servicemate.llm import make_client
s = get_settings()
c = make_client(s)
t = time.perf_counter()
r = c.chat([{"role": "system", "content": "Reply only with JSON."},
            {"role": "user", "content": 'Extract {"intent", "title", "branch"}: Reserve Monsoon Tales at North'}],
           purpose="local_check", max_tokens=200, json_mode=True)
print("ok" if r.ok else "FAILED", f"{time.perf_counter() - t:.1f}s", r.text[:200] or r.error)
EOF
echo
echo "Done. Start the app on the local model with:  ./run_app_local.sh"
echo "(For the report numbers keep using the Google AI Studio model in .env; a local CPU model is slow.)"
