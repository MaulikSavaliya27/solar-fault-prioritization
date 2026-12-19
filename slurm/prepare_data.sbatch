#!/usr/bin/env bash
# Slurm job: download and build all merged datasets (CPU only, no GPU needed).
#
#   mkdir -p logs && sbatch slurm/prepare_data.sbatch   # from the repo folder (logs/ must exist first)
#   squeue -u $USER                             # check it is running
#   tail -f logs/prepare_data_<jobid>.out       # watch progress
#
# Compute nodes on some clusters have NO internet. This job checks first and
# exits with a clear message; in that case run `bash run_all.sh data` on the
# login node (or the cluster's data-transfer node) inside tmux instead.
# It is safe to resubmit: finished parts and finished PVIS-10K stations are skipped.
#
# Edit the partition/account lines for your cluster (ask your admin or run `sinfo`).
#SBATCH --job-name=prepare_data
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/prepare_data_%j.out
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
##SBATCH --partition=cpu
##SBATCH --account=your_account

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
[ -f "$HOME/venv/bin/activate" ] && source "$HOME/venv/bin/activate"

source slurm/lib.sh
echo "node: $(hostname)  start: $(date)"
if ! python3 -I -c "import urllib.request; urllib.request.urlopen('https://zenodo.org', timeout=20)" 2>/dev/null; then
    echo "ERROR: this compute node cannot reach zenodo.org (no internet, or Zenodo is down)."
    echo "If it stays that way, cancel the jobs and run: bash slurm/run_everything.sh --prep-on-login  (inside tmux)"
    exit 1
fi
run_or_requeue bash run_all.sh data "${PROFILE:-quota25}"
