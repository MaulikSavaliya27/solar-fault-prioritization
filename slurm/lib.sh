# Keeps a job going until its work is finished. Sourced by the .sbatch files.
#
# run_or_requeue COMMAND...
#   - shortly before the time limit (signal USR1) it stops the command and puts the job back in the queue
#   - if the command fails, it retries the job up to MAX_RETRIES times (default 3), then gives up with an error
# The commands save their progress, so every restart continues where the last one stopped.
# The job keeps its id when requeued, so jobs that depend on it keep waiting.
requeue_self() {
    echo "requeueing job $SLURM_JOB_ID at $(date)"
    scontrol requeue "$SLURM_JOB_ID" && { sleep 30; exit 0; }
    echo "this cluster does not allow requeueing: run 'bash slurm/run_everything.sh' again to continue"
    exit 1
}
run_or_requeue() {
    local tries="logs/.retries_$SLURM_JOB_ID" rc
    mkdir -p logs
    on_limit() { echo "time limit is near"; kill -TERM "$PID" 2>/dev/null; wait "$PID" 2>/dev/null; requeue_self; }
    trap on_limit USR1
    "$@" & PID=$!
    wait "$PID"; rc=$?
    trap - USR1
    [ $rc -eq 0 ] && { rm -f "$tries"; return 0; }
    echo "command failed (exit $rc): $*"
    [ $rc -eq 78 ] && exit 1   # data not complete: a retry would not help
    echo x >> "$tries"
    if [ "$(wc -l < "$tries")" -le "${MAX_RETRIES:-3}" ]; then requeue_self; fi
    echo "GIVING UP after ${MAX_RETRIES:-3} retries. Fix the error above, then run 'bash slurm/run_everything.sh' again."
    exit 1
}

# longest run time a partition allows (no name = the default partition)
limit_of() {
    local t; t="$(sinfo -h ${1:+-p "$1"} -o '%P %l' | awk -v p="$1" 'p != "" || $1 ~ /\*/ {print $2; exit}')"
    case "$t" in infinite|n/a|"") t="2-00:00:00" ;; esac
    echo "$t"
}
