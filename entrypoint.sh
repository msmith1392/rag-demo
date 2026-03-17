#!/bin/bash
set -e

MODEL_NAME="mistral"

# Start Ollama daemon in the background
echo "[entrypoint] Starting Ollama daemon..."
ollama serve &
OLLAMA_PID=$!

# Wait for Ollama to be ready
echo "[entrypoint] Waiting for Ollama to be ready..."
until ollama list > /dev/null 2>&1; do
    sleep 1
done

# Pull the model if not already present
if ! ollama list | grep -q "^${MODEL_NAME}"; then
    echo "[entrypoint] Model not found. Downloading via Ollama (one-time, ~4GB)..."
    ollama pull "$MODEL_NAME"
    echo "[entrypoint] Model downloaded."
else
    echo "[entrypoint] Model already present, skipping download."
fi

echo "[entrypoint] Starting Flask app..."
exec python app.py
