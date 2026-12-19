#!/usr/bin/env bash
# Install PyTorch and fetch the starting weights, once the data is built. Submitted by slurm/run_everything.sh.
#SBATCH --job-name=setup_train
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/setup_train_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source slurm/lib.sh
run_or_requeue bash slurm/setup_env.sh train
