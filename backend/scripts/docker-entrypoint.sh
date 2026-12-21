#!/bin/sh
# Prepares the data volume, then runs the given command (uvicorn by default).
set -eu
DATA_DIR="${RAGSHIELD_DATA_DIR:-/data}"
SEED_DIR="${RAGSHIELD_SEED_DIR:-/seed}"

mkdir -p "$DATA_DIR/evaluation" "$DATA_DIR/security-tests" "$DATA_DIR/uploads" "$DATA_DIR/chroma" "$DATA_DIR/hf-cache"

# Seed sample datasets / security suites on first start. Existing files are never overwritten, so edits survive upgrades.
for d in evaluation security-tests; do
  if [ -d "$SEED_DIR/$d" ]; then
    for f in "$SEED_DIR/$d"/*; do
      [ -f "$f" ] && [ ! -e "$DATA_DIR/$d/$(basename "$f")" ] && cp "$f" "$DATA_DIR/$d/"
    done
  fi
done
exec "$@"
