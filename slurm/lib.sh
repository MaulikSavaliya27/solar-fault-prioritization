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
run_child() {
    on_limit() {
        echo "time limit is near"
        [ -z "${PID:-}" ] || { kill -TERM "$PID" 2>/dev/null; wait "$PID" 2>/dev/null; }
        requeue_self
    }
    trap on_limit USR1   # stays active, so a limit between two commands is not missed either
    "$@" & PID=$!
    wait "$PID"; local rc=$?
    PID=""
    return $rc
}
run_or_requeue() {
    local tries="logs/.retries_$SLURM_JOB_ID" rc
    mkdir -p logs
    run_child "$@"; rc=$?
    [ $rc -eq 0 ] && { rm -f "$tries"; return 0; }
    echo "command failed (exit $rc): $*"
    [ $rc -eq 78 ] && exit 1   # data not complete: a retry would not help
    echo x >> "$tries"
    if [ "$(wc -l < "$tries")" -le "${MAX_RETRIES:-3}" ]; then requeue_self; fi
    echo "GIVING UP after ${MAX_RETRIES:-3} retries. Fix the error above, then run 'bash slurm/run_everything.sh' again."
    exit 1
}

# try_step NAME COMMAND...   for jobs with several steps: a step that fails is repeated up to MAX_RETRIES times without
# giving up the machine, then it returns 1 so that the next step can go on. Time limits are handled as above.
try_step() {
    local name="$1" rc; shift
    local tries="logs/.retries_${SLURM_JOB_ID}_$name"
    while [ "$(cat "$tries" 2>/dev/null | wc -l)" -le "${MAX_RETRIES:-3}" ]; do
        run_child "$@"; rc=$?
        [ $rc -eq 0 ] && { rm -f "$tries"; return 0; }
        echo "$name failed (exit $rc) at $(date)"
        [ $rc -eq 78 ] && return 1   # data not complete: a retry would not help
        echo x >> "$tries"
        sleep 60
    done
    echo "GIVING UP on $name after ${MAX_RETRIES:-3} retries"
    return 1
}

# once NAME COMMAND...   skips a step that this job finished before it was restarted
once() {
    local mark="logs/.done_${SLURM_JOB_ID}_$1"; shift
    [ -f "$mark" ] && return 0
    "$@" && touch "$mark"
}

# longest run time a partition allows (no name = the default partition)
limit_of() {
    local t; t="$(sinfo -h ${1:+-p "$1"} -o '%P %l' | awk -v p="$1" 'p != "" || $1 ~ /\*/ {print $2; exit}')"
    case "$t" in infinite|n/a|"") t="2-00:00:00" ;; esac
    echo "$t"
}

# "2-00:00:00", "12:00:00", "30:00" or "45" -> minutes
minutes() {
    awk -v t="$1" 'BEGIN {
        if (split(t, a, "-") == 2) { split(a[2], b, ":"); print a[1] * 1440 + b[1] * 60 + b[2]; exit }
        n = split(t, b, ":"); print (n == 3) ? b[1] * 60 + b[2] : b[1] + 0 }'
}

# submit_fit TIME SBATCH_ARGUMENTS...   prints the job id
# Many clusters have a limit per user (QOS) that is shorter than the partition's. If the time is refused, shorter
# ones are tried. Jobs continue where they stopped, so a short limit only means more restarts.
submit_fit() {
    local start m id err; start="$(minutes "$1")"; shift
    err="$(mktemp)"
    for m in "$start" 2880 1440 720 480 360 240 180 120 60 30; do
        if [ "$m" -gt "$start" ]; then continue; fi
        if id="$(sbatch --parsable --time="$m" "$@" 2> "$err")"; then
            [ "$m" = "$start" ] || echo "  this cluster allows $m minutes per run: the job will restart itself as often as needed" >&2
            rm -f "$err"; echo "${id%%;*}"; return 0
        fi
        grep -qE 'WallDuration|Requested time limit' "$err" || break
    done
    cat "$err" >&2
    if grep -q MaxSubmit "$err"; then
        echo "You have as many jobs in the queue as your account allows. Look at: squeue -u $USER" >&2
        echo "Wait for one to finish or cancel one you do not need (scancel <job id>), then run the same command again." >&2
    fi
    rm -f "$err"
    echo "Slurm refused the job. Show this message, and the output of: sacctmgr show qos format=name,maxwall,maxsubmitpu,maxjobspu,maxtrespu%40" >&2
    return 1
}

# The project's own Python environment, inside the project folder. ensure_env checks that the packages really load on
# this machine and repairs the environment if not (missing packages, missing pip, or another Python version here).
VENV="${VENV:-$PWD/.venv}"
ensure_env() {
    local load="import numpy, PIL, yaml, requests, imagehash"
    if "$VENV/bin/python" -c "$load" 2> /dev/null; then return 0; fi
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' || {
        echo "Python 3.9 or newer is needed, this machine has $(python3 --version 2>&1). Look for a newer one: module avail python"; return 1; }
    echo "setting up Python packages in $VENV"
    local flags=(); [ -z "${PYTORCH_MODULE:-}" ] || flags=(--system-site-packages)
    if ! "$VENV/bin/python" -m pip --version > /dev/null 2>&1; then
        python3 -m venv ${flags[@]+"${flags[@]}"} "$VENV" > /dev/null 2>&1 || true
    fi
    if ! "$VENV/bin/python" -m pip --version > /dev/null 2>&1; then
        # Ubuntu without the python3-venv package cannot add pip by itself: get it from the pip project
        python3 -m venv --without-pip ${flags[@]+"${flags[@]}"} "$VENV" \
            && python3 -c 'import sys, urllib.request as u; u.urlretrieve("https://bootstrap.pypa.io/get-pip.py", sys.argv[1])' "$VENV/get-pip.py" \
            && "$VENV/bin/python" "$VENV/get-pip.py" --no-cache-dir || { echo "could not create a Python environment in $VENV"; return 1; }
    fi
    "$VENV/bin/python" -m pip install --no-cache-dir -r requirements.txt || { echo "installing the packages failed"; return 1; }
    "$VENV/bin/python" -c "$load" || { echo "the packages are installed but do not load"; return 1; }
    echo "Python packages are ready"
}
