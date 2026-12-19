#!/usr/bin/env bash
# Train one model to the end, then evaluate it. slurm/run_everything.sh trains all of them; this is for one model by hand:
#   sbatch --partition=<gpu partition> slurm/train.sbatch detect configs/detect_rgb.yaml
#SBATCH --job-name=train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/train_%x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source slurm/env.sh; source slurm/lib.sh
STAGE="$1" CONFIG="$2"
echo "== $STAGE $CONFIG on $(hostname) at $(date), restart ${SLURM_RESTART_COUNT:-0}"
run_or_requeue python -m "solar_fault.$STAGE" train --config "$CONFIG"
for split in val test; do
    run_or_requeue python -m "solar_fault.$STAGE" eval --config "$CONFIG" --split $split
done
echo "FINISHED $CONFIG at $(date)"
