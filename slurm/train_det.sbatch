#!/usr/bin/env bash
# Train and evaluate the detector. Saves every epoch; near the time limit it requeues itself and resumes.
#   sbatch --partition=<gpu partition> slurm/train_det.sbatch                                # RGB
#   sbatch --partition=<gpu partition> slurm/train_det.sbatch configs/detect_thermal.yaml    # then thermal
#SBATCH --job-name=train_det
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@120
#SBATCH --output=train_det_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source slurm/env.sh
CONFIG="${1:-configs/detect_rgb.yaml}"
requeue() {
    echo "time limit near: requeueing job $SLURM_JOB_ID"
    kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null
    scontrol requeue "$SLURM_JOB_ID" || echo "requeue not allowed here: submit the same command again to resume"
    exit 0
}
trap requeue USR1
python -m solar_fault.detect train --config "$CONFIG" & PID=$!
wait "$PID"; rc=$?
[ $rc -eq 0 ] || { echo "training failed (exit $rc)"; exit $rc; }
for split in val test; do
    python -m solar_fault.detect eval --config "$CONFIG" --split $split & PID=$!
    wait "$PID" || exit 1
done
