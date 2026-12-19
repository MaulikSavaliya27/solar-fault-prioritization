#!/usr/bin/env bash
# Run the notebook on the trained models and collect the weights for the web app.
#SBATCH --job-name=report
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/report_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source slurm/env.sh; source slurm/lib.sh
python -m solar_fault.pipeline runs models
run_or_requeue python -m solar_fault.run_notebook
