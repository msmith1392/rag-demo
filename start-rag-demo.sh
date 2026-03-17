#!/bin/bash
set -e

IMAGE_NAME="rag-demo"
CONTAINER_NAME="rag-demo"
PORT="5000"
PODMAN_CONN="rag-demo"

# Resolve working directory cross-platform (handles Git Bash on Windows)
resolve_path() {
    if command -v cygpath &> /dev/null; then
        cygpath -w "$(pwd)"
    else
        pwd
    fi
}

# Check Podman is available
if ! command -v podman &> /dev/null; then
    echo "[error] Podman is not installed or not on PATH"
    exit 1
fi

# Check the rag-demo machine is running
if ! podman --connection "${PODMAN_CONN}" system info > /dev/null 2>&1; then
    echo "[error] Podman machine '${PODMAN_CONN}' is not running."
    echo "        Start it with: podman machine start ${PODMAN_CONN}"
    exit 1
fi

# Check if container is already running
if podman --connection "${PODMAN_CONN}" ps --format "{{.Names}}" | grep -q "^${CONTAINER_NAME}$"; then
    echo "[rag-demo] Already running at http://localhost:${PORT}"
    exit 0
fi

# Remove stopped container with same name if it exists
if podman --connection "${PODMAN_CONN}" ps -a --format "{{.Names}}" | grep -q "^${CONTAINER_NAME}$"; then
    echo "[rag-demo] Removing stopped container..."
    podman --connection "${PODMAN_CONN}" rm "${CONTAINER_NAME}"
fi

# Build image
echo "[rag-demo] Building image..."
podman --connection "${PODMAN_CONN}" build -t "${IMAGE_NAME}" .

# Ensure uploads dir exists for bind mount
mkdir -p uploads

# Create named volume if it doesn't exist
podman --connection "${PODMAN_CONN}" volume create ollama-models > /dev/null 2>&1 || true

echo "[rag-demo] Starting container..."
podman --connection "${PODMAN_CONN}" run -d \
    --name "${CONTAINER_NAME}" \
    -p "${PORT}:5000" \
    -e FLASK_DEBUG=false \
    -e MAX_UPLOAD_MB=50 \
    -v ollama-models:/root/.ollama \
    -v "$(resolve_path)/uploads:/app/uploads" \
    "${IMAGE_NAME}"

echo "[rag-demo] Container started."
echo "[rag-demo] First run will download the Mistral model (~4GB) — this may take several minutes."
echo "[rag-demo] Tailing logs (Ctrl+C to stop following — container keeps running)..."
echo ""
podman --connection "${PODMAN_CONN}" logs -f "${CONTAINER_NAME}"
