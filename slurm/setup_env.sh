#!/usr/bin/env bash
# Run on the login node from the repo folder.
#   bash slurm/setup_env.sh data    small packages for building the data (~0.2 GB)
#   bash slurm/setup_env.sh train   adds PyTorch + YOLO (5-7 GB); run after the data is built
# With a cluster PyTorch module: export PYTORCH_MODULE=<name> before the FIRST call, and for every job.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${VENV:-$HOME/venv}"
if [ -n "${PYTORCH_MODULE:-}" ]; then module load "$PYTORCH_MODULE"; fi
[ -d "$VENV" ] || python3 -m venv ${PYTORCH_MODULE:+--system-site-packages} "$VENV"
source "$VENV/bin/activate"
case "${1:-}" in
  data) pip install --no-cache-dir -r requirements.txt ;;
  train)
    if [ -n "${PYTORCH_MODULE:-}" ]; then grep -v '^torch' requirements-train.txt | pip install --no-cache-dir -r /dev/stdin
    else pip install --no-cache-dir -r requirements-train.txt; fi
    source slurm/env.sh
    # fetch starting weights here, because compute nodes may have no internet
    python - <<'PY'
from pathlib import Path
from solar_data.common import download
from ultralytics import YOLO, settings
settings.update({"sync": False})
for w in ("yolo11n.pt", "yolo11m.pt"):
    try:  # the makers' own copy; works where github.com is blocked
        download(f"https://huggingface.co/Ultralytics/YOLO11/resolve/main/{w}", Path(w), retries=3)
    except Exception as e:
        print(f"Hugging Face failed ({e}), trying GitHub")
    YOLO(w)
import torch, torchvision
for m in ("convnext_tiny", "resnet18", "resnet34"):
    getattr(torchvision.models, m)(weights="DEFAULT")
print("torch", torch.__version__, "built for CUDA", torch.version.cuda)
PY
    ;;
  *) echo "usage: bash slurm/setup_env.sh data|train"; exit 2 ;;
esac
du -sh "$VENV"; quota -s 2>/dev/null || true
