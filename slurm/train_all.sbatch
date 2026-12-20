#!/usr/bin/env bash
# Everything after the data, in one job: install PyTorch, short test, train and evaluate the 5 models one after the
# other, report. One job, because student accounts are often allowed only a few at once. Submitted by run_everything.sh.
# After a time limit it goes back in the queue and continues; steps this job already finished are skipped.
#SBATCH --job-name=train_all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/train_all_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source slurm/lib.sh
echo "== all training on $(hostname) at $(date), restart ${SLURM_RESTART_COUNT:-0}"
FAILED=()
[ "${SETUP_DONE:-0}" = 1 ] || once setup run_or_requeue bash slurm/setup_env.sh train
once smoke run_or_requeue bash slurm/smoke.sbatch
source slurm/env.sh

model() {  # name, stage, config: a model that keeps failing does not stop the others
    echo; echo "== $1 at $(date)"
    if once "$1" try_step "$1" python -m "solar_fault.$2" train --config "$3" \
        && once "$1.val" try_step "$1.val" python -m "solar_fault.$2" eval --config "$3" --split val \
        && once "$1.test" try_step "$1.test" python -m "solar_fault.$2" eval --config "$3" --split test; then
        echo "FINISHED $1 at $(date)"
    else
        FAILED+=("$1"); return 1
    fi
}
model cls_resnet18 classify configs/classify_baseline.yaml
model cls_convnext classify configs/classify.yaml
model seg_unet segment configs/segment.yaml
if model det_rgb detect configs/detect_rgb.yaml; then
    model det_thermal detect configs/detect_thermal.yaml
else
    FAILED+=("det_thermal (it starts from det_rgb)")
fi

echo; echo "== manual search and advice"
export HF_HUB_OFFLINE=1
if once manuals.index try_step manuals.index python -m solar_fault.manuals index \
    && once manuals.eval try_step manuals.eval python -m solar_fault.manuals eval \
    && once manuals.advise try_step manuals.advise python -m solar_fault.manuals advise; then echo "FINISHED manuals at $(date)"
else FAILED+=("manual search and advice"); fi

echo; echo "== report"
try_step weights python -m solar_fault.pipeline runs models || FAILED+=("weights for the web app")
try_step report python -m solar_fault.run_notebook || FAILED+=("report")
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "NOT COMPLETE. Problems:"; printf '  - %s\n' "${FAILED[@]}"
    echo "The reason is further up in this log. Afterwards run 'bash slurm/run_everything.sh' again; finished work is skipped."
    exit 1
fi
echo "ALL DONE: runs/report/solar_fault_models.html and models/"
