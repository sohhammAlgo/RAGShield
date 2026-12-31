#!/bin/sh
# Downloads an Ollama model into the compose "ollama" volume.  Usage: ./scripts/pull-model.sh [model]
set -eu
MODEL="${1:-${RAGSHIELD_OLLAMA_MODEL:-llama3.2:3b}}"
docker compose exec ollama ollama pull "$MODEL"
echo "Pulled $MODEL. Restart is not required."
