#!/usr/bin/env bash
# Download every dataset and merge them into the training sets. One command, on the cluster:
#
#   bash download_data.sh            # as a Slurm job if Slurm is there, otherwise right here
#   bash download_data.sh --here     # right here, for when compute nodes have no internet (use tmux)
#   bash download_data.sh --status   # show what is ready
#
# Safe to run again: finished parts are skipped and broken downloads continue.
# Limits for a 20/25 GB quota are the default; with a confirmed 50 GB: PROFILE=quota50 bash download_data.sh
set -euo pipefail
cd "$(dirname "$0")"
source slurm/lib.sh
VENV="${VENV:-$HOME/venv}"
MODE="${1:-}"
case "$MODE" in ""|--here|--status) ;; *) echo "usage: bash download_data.sh [--here|--status]"; exit 2 ;; esac

status() { "$VENV/bin/python" -m solar_data.status data; }
[ -x "$VENV/bin/python" ] || { [ "$MODE" = --status ] && { echo "Nothing downloaded yet."; exit 0; }; bash slurm/setup_env.sh data; }
if [ "$MODE" = --status ]; then status; exit 0; fi

if [ "$MODE" = "" ] && command -v sbatch > /dev/null; then
    if squeue -h -u "$USER" -o "%j" | grep -qx prepare_data; then
        echo "The data job is already in the queue: squeue -u $USER"; exit 1
    fi
    mkdir -p logs
    ID="$(sbatch --parsable ${CPU_PARTITION:+--partition=$CPU_PARTITION} --time="$(limit_of "${CPU_PARTITION:-}")" \
        --export="ALL,PROFILE=${PROFILE:-quota25}" slurm/prepare_data.sbatch)"
    ID="${ID%%;*}"
    echo "Submitted data job $ID. You can log out; it continues by itself."
    echo "  watch:   tail -f logs/prepare_data_$ID.out"
    echo "  status:  bash download_data.sh --status"
    echo "When everything is ready: bash slurm/run_everything.sh"
else
    rc=0
    PYTHON="$VENV/bin/python" bash run_all.sh data "${PROFILE:-quota25}" || rc=$?
    status
    exit $rc
fi
