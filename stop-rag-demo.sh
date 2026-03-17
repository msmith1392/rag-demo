#!/bin/bash

CONTAINER_NAME="rag-demo"
PODMAN_CONN="rag-demo"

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

# Check if container exists at all
if ! podman --connection "${PODMAN_CONN}" ps -a --format "{{.Names}}" | grep -q "^${CONTAINER_NAME}$"; then
    echo "[rag-demo] No container found — nothing to stop."
    exit 0
fi

# Stop if running
if podman --connection "${PODMAN_CONN}" ps --format "{{.Names}}" | grep -q "^${CONTAINER_NAME}$"; then
    echo "[rag-demo] Stopping container..."
    podman --connection "${PODMAN_CONN}" stop "${CONTAINER_NAME}"
else
    echo "[rag-demo] Container is already stopped."
fi

# Remove the container (image and volumes are kept)
podman --connection "${PODMAN_CONN}" rm "${CONTAINER_NAME}"
echo "[rag-demo] Done. Run ./start.sh to start again."
