#!/usr/bin/env bash
# Only the manual search, the repair advice and the report, with models that are already trained:
#   sbatch --partition=gpu slurm/advice.sbatch
#SBATCH --job-name=report
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/advice_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source slurm/env.sh; source slurm/lib.sh
FAILED=()
try_step packages python -m pip install -q --no-cache-dir -r requirements-train.txt || echo "could not update the packages, going on"
if [ ! -f runs/manuals/metrics.json ]; then
    try_step manuals.index python -m solar_fault.manuals index && try_step manuals.eval python -m solar_fault.manuals eval \
        || FAILED+=("manual search")
fi
try_step manuals.advise python -m solar_fault.manuals advise || FAILED+=("advice")
try_step weights python -m solar_fault.pipeline runs models || FAILED+=("weights for the web app")
try_step report python -m solar_fault.run_notebook || FAILED+=("report")
if [ ${#FAILED[@]} -gt 0 ]; then echo "NOT COMPLETE. Problems: ${FAILED[*]}"; exit 1; fi
echo "ALL DONE: runs/report/solar_fault_models.html and models/"
