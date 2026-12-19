"""The job scripts, run with stand-ins for the Slurm commands."""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
STUBS = {
    "sbatch": 'for a in "$@"; do case "$a" in --time=*) t="${a#--time=}";; esac; done; '
              'if [ "$t" -gt "$(cat maxwall 2>/dev/null || echo 99999)" ]; then '
              'echo "sbatch: error: QOSMaxWallDurationPerJobLimit" >&2; exit 1; fi; '
              'if [ -f refuse ]; then echo "sbatch: error: QOSMaxSubmitJobPerUserLimit (time limits)" >&2; echo x >> refused; exit 1; fi; n=$(($(cat n 2>/dev/null || echo 100) + 1)); echo $n > n; echo "$n $*" >> sbatch.log; echo "$n;cluster"',
    "sinfo": 'case "$*" in *%G*) echo "cpu* (null) up"; echo "gpuq gpu:a100:2 up";; *gpuq*) echo "gpuq 12:00:00";; '
             '*) echo "cpu* infinite"; echo "gpuq 12:00:00";; esac',
    "squeue": "cat queue 2>/dev/null; true",
    "scontrol": 'echo "$*" >> scontrol.log; [ ! -f no_requeue ]',
    "sleep": 'exec /usr/bin/sleep "${SLEEP_AS:-$1}"',
}


@pytest.fixture
def sh(tmp_path):
    shutil.copytree(REPO / "slurm", tmp_path / "slurm")
    shutil.copy(REPO / "download_data.sh", tmp_path)
    for d in ("bin", "venv/bin"):
        (tmp_path / d).mkdir(parents=True)
    py = tmp_path / "venv/bin/python"  # an environment whose packages load
    py.write_text("#!/usr/bin/env bash\nexit 0\n", newline="\n")
    py.chmod(0o755)
    for name, body in STUBS.items():
        p = tmp_path / "bin" / name
        p.write_text(f"#!/usr/bin/env bash\n{body}\n", newline="\n")
        p.chmod(0o755)

    def run(script, **env):
        return subprocess.run([shutil.which("bash"), "-c", 'export PATH="$PWD/bin:$PATH"; ' + script], cwd=tmp_path,
                              capture_output=True, text=True, timeout=60,
                              env={**os.environ, "USER": "me", "VENV": "venv", "SLURM_JOB_ID": "7", **env})
    return run, tmp_path


def test_chain_order(sh):
    run, d = sh
    r = run("bash slurm/run_everything.sh")
    assert r.returncode == 0, r.stdout + r.stderr
    jobs = {}
    for line in (d / "sbatch.log").read_text().splitlines():
        dep = re.search(r"--dependency=(\S+)", line)
        name = re.search(r"--job-name=(\S+)", line)
        key = name[1] if name else re.search(r"slurm/(\w+)\.sbatch", line)[1]
        jobs[key] = (line.split()[0], dep[1] if dep else "", line)
    i = {k: v[0] for k, v in jobs.items()}
    dep = {k: v[1] for k, v in jobs.items()}
    assert dep["prepare_data"] == "" and dep["setup_train"] == f"afterany:{i['prepare_data']}"
    assert dep["smoke"] == f"afterok:{i['setup_train']}" and dep["det_thermal"] == f"afterok:{i['det_rgb']}"
    for k in ("cls_convnext", "cls_resnet18", "seg_unet", "det_rgb"):
        assert dep[k] == f"afterok:{i['smoke']}" and "--time=720 " in jobs[k][2] and "--partition=gpuq" in jobs[k][2]
    assert "--time=2880 " in jobs["prepare_data"][2] and "gpuq" not in jobs["prepare_data"][2]
    assert dep["report"].startswith("afterany:") and dep["report"].count(":") == 5


def test_second_submit_is_refused_while_running(sh):
    run, d = sh
    (d / "queue").write_text("det_rgb\n")
    assert run("bash slurm/run_everything.sh").returncode == 1 and not (d / "sbatch.log").exists()


def test_download_command(sh):
    run, d = sh
    (d / "run_all.sh").write_text('echo "$PYTHON $*" >> run_all.log; exit 1\n', newline="\n")
    r = run("bash download_data.sh")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "--time=2880 " in (d / "sbatch.log").read_text() and "data job 101." in r.stdout
    r = run("bash download_data.sh --here", PROFILE="quota50")
    assert r.returncode == 1  # a failed download is not reported as success
    assert (d / "run_all.log").read_text() == "venv/bin/python data quota50\n"
    (d / "queue").write_text("prepare_data\n")
    assert run("bash download_data.sh").returncode == 1 and len((d / "sbatch.log").read_text().splitlines()) == 1


# python3 on an Ubuntu machine without python3-venv: 'venv' leaves an environment without pip and fails
PYTHON3 = r'''case "$*" in
  *version_info*) exit 0 ;;
  "-m venv"*) for d; do :; done; mkdir -p "$d/bin"; cp bin/envpython "$d/bin/python"; case "$*" in *without-pip*) exit 0;; *) exit 1;; esac ;;
  *get-pip.py*) touch "${@: -1}"; echo fetched >> steps ;;
esac'''
ENVPYTHON = r'''h="$(dirname "$0")"
case "$*" in
  "-c import"*) [ -f "$h/packages" ] ;;
  "-m pip --version") [ -f "$h/pip" ] ;;
  *get-pip.py*) touch "$h/pip"; echo pip >> steps ;;
  "-m pip install"*) [ -f "$h/pip" ] && touch "$h/packages" && echo packages >> steps ;;
esac'''


@pytest.mark.parametrize("broken", ["no environment", "no pip", "no packages"])
def test_python_environment_is_repaired(sh, broken):
    run, d = sh
    for name, body in (("python3", PYTHON3), ("envpython", ENVPYTHON)):
        (d / "bin" / name).write_text(f"#!/usr/bin/env bash\n{body}\n", newline="\n")
        (d / "bin" / name).chmod(0o755)
    shutil.rmtree(d / "venv")
    if broken != "no environment":
        (d / "venv/bin").mkdir(parents=True)
        shutil.copy(d / "bin/envpython", d / "venv/bin/python")
    if broken == "no packages":
        (d / "venv/bin/pip").touch()
    r = run("source slurm/lib.sh; ensure_env && ensure_env")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (d / "steps").read_text().split() == (["packages"] if broken == "no packages" else ["fetched", "pip", "packages"])


def test_shorter_times_are_tried_when_refused(sh):
    run, d = sh
    for t, m in {"2-00:00:00": 2880, "1-12:30:00": 2190, "12:00:00": 720, "30:00": 30, "45": 45}.items():
        assert run(f"source slurm/lib.sh; minutes {t}").stdout.strip() == str(m)
    (d / "maxwall").write_text("240")
    r = run("bash slurm/run_everything.sh")
    assert r.returncode == 0, r.stdout + r.stderr
    times = [int(re.search(r"--time=(\d+)", l)[1]) for l in (d / "sbatch.log").read_text().splitlines()]
    assert times == [240, 120, 15, 240, 240, 240, 240, 240, 60]
    (d / "maxwall").unlink()
    (d / "refuse").touch()  # another kind of refusal: stop at once and show it
    r = run("source slurm/lib.sh; submit_fit 12:00:00 x.sbatch")
    assert r.returncode == 1 and "QOSMaxSubmitJobPerUserLimit" in r.stderr and (d / "refused").read_text() == "x\n"


def test_time_limit_requeues_the_job(sh):
    run, d = sh
    r = run('source slurm/lib.sh; (/usr/bin/sleep 1; kill -USR1 $$) & run_or_requeue /usr/bin/sleep 40; echo AFTER', SLEEP_AS="0")
    assert r.returncode == 0 and "time limit is near" in r.stdout and "AFTER" not in r.stdout
    assert (d / "scontrol.log").read_text() == "requeue 7\n"
    (d / "no_requeue").touch()  # must count as a failure, or the next job would start too early
    r = run('source slurm/lib.sh; (/usr/bin/sleep 1; kill -USR1 $$) & run_or_requeue /usr/bin/sleep 40', SLEEP_AS="0")
    assert r.returncode == 1


def test_failures_are_retried_three_times(sh):
    run, d = sh
    codes = [run("source slurm/lib.sh; run_or_requeue false; echo AFTER", SLEEP_AS="0").returncode for _ in range(4)]
    assert codes == [0, 0, 0, 1]
    assert (d / "scontrol.log").read_text().count("requeue") == 3
    (d / "scontrol.log").unlink()
    assert run("source slurm/lib.sh; run_or_requeue bash -c 'exit 78'", SLURM_JOB_ID="8").returncode == 1
    assert not (d / "scontrol.log").exists()  # incomplete data is not retried
    r = run("source slurm/lib.sh; run_or_requeue true; echo AFTER")
    assert r.returncode == 0 and "AFTER" in r.stdout and not (d / "logs/.retries_7").exists()
