#!/usr/bin/env bash
# Submit the whole project with one command, from the login node:
#
#   bash slurm/run_everything.sh                    # data, setup, test, all training, report
#   bash slurm/run_everything.sh --prep-on-login    # if compute nodes have no internet (run inside tmux)
#
# You can log out afterwards. Each job starts when the one it needs has finished, and continues by itself after a
# time limit, a node failure or a short error. Running this again is safe: finished work is skipped.
# Options: PARTITION=<gpu partition>  CPU_PARTITION=<partition for data>  TIME=<limit>  PROFILE=quota25|quota50
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs runs
PREP_LOGIN=0; [ "${1:-}" = "--prep-on-login" ] && PREP_LOGIN=1

if squeue -h -u "$USER" -o "%j" 2>/dev/null | grep -qE '^(prepare_data|setup_train|smoke|det_rgb|det_thermal|cls_convnext|cls_resnet18|seg_unet|report)$'; then
    echo "Jobs from this project are already in the queue (see: squeue -u $USER)."
    echo "Two copies would write to the same files. Cancel the old ones first with scancel."
    exit 1
fi
if [ -z "${PARTITION:-}" ]; then
    PARTITION="$(sinfo -h -o '%P %G %a' | awk '$2 ~ /gpu/ && $3 == "up" {sub(/\*/, "", $1); print $1; exit}')"
    [ -n "$PARTITION" ] || { echo "No GPU partition found. Look at 'sinfo' and run: PARTITION=<name> bash slurm/run_everything.sh"; exit 1; }
fi
# longest time the partition allows; jobs requeue themselves when it runs out
limit_of() {
    local t; t="$(sinfo -h ${1:+-p "$1"} -o '%P %l' | awk -v p="$1" 'p != "" || $1 ~ /\*/ {print $2; exit}')"
    case "$t" in infinite|n/a|"") t="2-00:00:00" ;; esac
    echo "$t"
}
TIME="${TIME:-$(limit_of "$PARTITION")}"
echo "GPU partition: $PARTITION, time per run: $TIME"
# jobs whose requirement failed for good are removed instead of waiting forever
GPU=(--parsable --kill-on-invalid-dep=yes --partition="$PARTITION")
CPU=(--parsable --kill-on-invalid-dep=yes ${CPU_PARTITION:+--partition=$CPU_PARTITION} --export="ALL,PROFILE=${PROFILE:-quota25}")
submit() { local id; id="$(sbatch "$@")" || { echo "sbatch refused: $*" >&2; return 1; }; echo "${id%%;*}"; }

[ -d "${VENV:-$HOME/venv}" ] || bash slurm/setup_env.sh data
if [ $PREP_LOGIN = 1 ]; then
    bash run_all.sh data "${PROFILE:-quota25}" || echo "Some data is missing (see above). Models whose data is complete will still train."
    bash slurm/setup_env.sh train
    SMOKE=$(submit "${GPU[@]}" slurm/smoke.sbatch)
else
    DATA=$(submit "${CPU[@]}" --time="$(limit_of "${CPU_PARTITION:-}")" slurm/prepare_data.sbatch)
    # afterany: if one download is blocked, the models whose own data is complete still train
    SETUP=$(submit "${CPU[@]}" --dependency=afterany:$DATA slurm/setup_train.sbatch)
    SMOKE=$(submit "${GPU[@]}" --dependency=afterok:$SETUP slurm/smoke.sbatch)
fi
train() { submit "${GPU[@]}" --time="$TIME" --job-name="$1" --dependency="afterok:$2" slurm/train.sbatch "$3" "$4"; }
CLS=$(train cls_convnext "$SMOKE" classify configs/classify.yaml)
BASE=$(train cls_resnet18 "$SMOKE" classify configs/classify_baseline.yaml)
SEG=$(train seg_unet "$SMOKE" segment configs/segment.yaml)
RGB=$(train det_rgb "$SMOKE" detect configs/detect_rgb.yaml)
THERMAL=$(train det_thermal "$RGB" detect configs/detect_thermal.yaml)
REPORT=$(submit "${GPU[@]}" --dependency="afterany:$CLS:$BASE:$SEG:$RGB:$THERMAL" slurm/report.sbatch)

echo "submitted. smoke test: $SMOKE, training: $CLS $BASE $SEG $RGB $THERMAL, report: $REPORT"
echo "watch:    squeue -u $USER"
echo "stop all: scancel -u $USER   (this cancels ALL your jobs)"
echo "results:  runs/report/solar_fault_models.html and models/"
