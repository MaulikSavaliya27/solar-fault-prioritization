#!/usr/bin/env bash
# Submit the whole project with one command, from the login node:
#
#   bash slurm/run_everything.sh                    # data, setup, test, all training, report
#   bash slurm/run_everything.sh --prep-on-login    # if compute nodes have no internet (run inside tmux)
#
# You can log out afterwards. It submits at most two jobs: the data (skipped if complete, or if that job is already in the
# queue) and slurm/train_all.sbatch, which waits for it. Both continue by themselves after a time limit, a node failure or
# a short error. Running this again is safe: finished work is skipped.
# Options: PARTITION=<gpu partition>  CPU_PARTITION=<partition for data>  TIME=<limit>  PROFILE=quota25|quota50
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/lib.sh
mkdir -p logs runs
PREP_LOGIN=0; [ "${1:-}" = "--prep-on-login" ] && PREP_LOGIN=1

QUEUE="$(squeue -h -u "$USER" -o "%i %j" 2>/dev/null || true)"
# two copies would write to the same files (the last names are from an older version of this script)
BUSY="$(awk '$2 ~ /^(train_all|setup_train|smoke|det_rgb|det_thermal|cls_convnext|cls_resnet18|seg_unet|report)$/' <<< "$QUEUE")"
if [ -n "$BUSY" ]; then
    echo "Training jobs of this project are already in the queue:"; echo "$BUSY"
    echo "Wait until they finish, or cancel them with: scancel $(awk '{printf "%s ", $1}' <<< "$BUSY")"
    exit 1
fi
DATA="$(awk '$2 == "prepare_data" {print $1; exit}' <<< "$QUEUE")"
if [ -n "$DATA" ] && [ $PREP_LOGIN = 1 ]; then echo "The data job $DATA is still in the queue; cancel it first: scancel $DATA"; exit 1; fi
data_ready() { for s in thermal_cls el_seg det_rgb det_thermal; do [ -f "data/merged/.ready_$s" ] || return 1; done; }

if [ -z "${PARTITION:-}" ]; then
    PARTITION="$(sinfo -h -o '%P %G %a' | awk '$2 ~ /gpu/ && $3 == "up" {sub(/\*/, "", $1); print $1; exit}')"
    [ -n "$PARTITION" ] || { echo "No GPU partition found. Look at 'sinfo' and run: PARTITION=<name> bash slurm/run_everything.sh"; exit 1; }
fi
# longest time the partition allows; jobs requeue themselves when it runs out
TIME="${TIME:-$(limit_of "$PARTITION")}"
echo "GPU partition: $PARTITION, longest time per run: $TIME"
# jobs whose requirement failed for good are removed instead of waiting forever
GPU=(--kill-on-invalid-dep=yes --partition="$PARTITION")
CPU=(--kill-on-invalid-dep=yes ${CPU_PARTITION:+--partition=$CPU_PARTITION} --export="ALL,PROFILE=${PROFILE:-quota25}")

ensure_env
WAIT=()
if data_ready && [ -z "$DATA" ]; then
    echo "The data is complete."
elif [ $PREP_LOGIN = 1 ]; then
    PYTHON="$VENV/bin/python" bash run_all.sh data "${PROFILE:-quota25}" || echo "Some data is missing (see above). Models whose data is complete will still train."
else
    if [ -n "$DATA" ]; then echo "Using the data job that is already in the queue: $DATA"
    else DATA=$(submit_fit "$(limit_of "${CPU_PARTITION:-}")" "${CPU[@]}" slurm/prepare_data.sbatch); echo "Submitted data job $DATA"; fi
    # afterany: if one download is blocked, the models whose own data is complete still train
    WAIT=(--dependency="afterany:$DATA")
fi
# with --prep-on-login the installation also happens here, because it needs internet
if [ $PREP_LOGIN = 1 ]; then bash slurm/setup_env.sh train; fi
TRAIN=$(submit_fit "$TIME" "${GPU[@]}" ${WAIT[@]+"${WAIT[@]}"} --export="ALL,SETUP_DONE=$PREP_LOGIN" slurm/train_all.sbatch)

echo "Submitted training job $TRAIN.${DATA:+ It starts after data job $DATA.} You can log out; it continues by itself."
echo "  watch:    tail -f logs/train_all_$TRAIN.out   (the file appears when the job starts)"
echo "  queue:    squeue -u $USER"
echo "  results:  runs/report/solar_fault_models.html and models/"
