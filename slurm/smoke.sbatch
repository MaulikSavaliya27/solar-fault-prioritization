#!/usr/bin/env bash
# Short GPU test on synthetic images: train 1 epoch, stop, resume, evaluate. Run before any long job.
#   sbatch --partition=<gpu partition> slurm/smoke.sbatch
#SBATCH --job-name=smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=smoke_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'" || exit 1
rm -rf runs/smoke runs/smoke_data
python -m solar_fault.make_smoke_data runs/smoke_data || exit 1
C="--config configs/detect_smoke.yaml"
python -m solar_fault.detect train $C --stop-after 1; rc=$?
[ $rc -eq 75 ] || { echo "SMOKE FAILED: first epoch (exit $rc)"; exit 1; }
python -m solar_fault.detect train $C || { echo "SMOKE FAILED: resume"; exit 1; }
[ "$(($(wc -l < runs/smoke/results.csv) - 1))" -eq 2 ] || { echo "SMOKE FAILED: expected 2 epochs in results.csv"; exit 1; }
python -m solar_fault.detect eval $C --split test || { echo "SMOKE FAILED: eval"; exit 1; }
echo "SMOKE PASSED"
