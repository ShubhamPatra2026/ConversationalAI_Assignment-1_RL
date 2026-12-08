#!/usr/bin/env bash
# Start ServiceMate on the LOCAL Ollama model (set up once with ./scripts/local_llm.sh).
# Leaves .env unchanged: these settings apply to this start only.   Usage: ./run_app_local.sh [port]
cd "$(dirname "$0")"
export SM_PROVIDER=openai_compat
export SM_BASE_URL=http://localhost:11434/v1
export SM_MODEL="${SM_LOCAL_MODEL:-servicemate-local}"
export SM_OLLAMA_MODEL="$SM_MODEL"
export SM_API_KEY=ollama            # Ollama ignores the key; set so no real key is sent to localhost
if ! curl -s -o /dev/null http://localhost:11434/api/tags; then
  echo "Starting the Ollama server..."
  (ollama serve > /tmp/ollama_serve.log 2>&1 &)
  sleep 3
fi
exec ./run_app.sh "$@"
