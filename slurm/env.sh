# Sourced by every training job.
if [ -n "${PYTORCH_MODULE:-}" ]; then module load "$PYTORCH_MODULE"; fi
VENV="${VENV:-$PWD/.venv}"
source "$VENV/bin/activate"
export YOLO_CONFIG_DIR="$PWD/runs/.yolo" TORCH_HOME="$PWD/runs/.torch" PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
mkdir -p "$YOLO_CONFIG_DIR" logs
