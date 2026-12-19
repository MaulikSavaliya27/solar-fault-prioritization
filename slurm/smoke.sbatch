#!/usr/bin/env bash
# Short GPU test of all three models on synthetic images: train 1 epoch, stop, resume, evaluate.
#   sbatch --partition=<gpu partition> slurm/smoke.sbatch
#SBATCH --job-name=smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/smoke_%j.out
#SBATCH --requeue
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'" || exit 1
rm -rf runs/smoke runs/smoke_cls runs/smoke_seg runs/smoke_data
python -m solar_fault.make_smoke_data runs/smoke_data || exit 1
check() {  # stage, config, run folder: 1 epoch, stop, resume, evaluate
    local m="solar_fault.$1" c="--config $2" hist rc
    python -m $m train $c --stop-after 1; rc=$?
    [ $rc -eq 75 ] || { echo "SMOKE FAILED: $1 first epoch (exit $rc)"; exit 1; }
    python -m $m train $c || { echo "SMOKE FAILED: $1 resume"; exit 1; }
    hist="$(ls runs/$3/results.csv runs/$3/history.csv 2>/dev/null)"
    [ "$(($(wc -l < "$hist") - 1))" -eq 2 ] || { echo "SMOKE FAILED: $1 did not run exactly 2 epochs"; exit 1; }
    python -m $m eval $c --split test || { echo "SMOKE FAILED: $1 eval"; exit 1; }
}
check detect configs/detect_smoke.yaml smoke
check classify configs/classify_smoke.yaml smoke_cls
check segment configs/segment_smoke.yaml smoke_seg
echo "SMOKE PASSED"
