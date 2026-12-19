#!/usr/bin/env bash
# Read-only summary of the cluster. Run on the login node: bash slurm/check_cluster.sh
echo "== partitions (name, time limit, GPUs, CPUs, memory MB, state)"; sinfo -o "%P %l %G %c %m %a" 2>&1
echo; echo "== accounts and limits"; sacctmgr -nP show assoc user="$USER" format=account,partition,qos,maxjobs 2>&1 | head
echo; echo "== limits per user (QOS)"; sacctmgr show qos format=name,maxwall,maxsubmitpu,maxjobspu,maxtrespu%40 2>&1 | head -20
echo; echo "== quota"; quota -s 2>&1
echo; echo "== filesystems"; df -h "$HOME" /scratch /work /data /project 2>/dev/null
echo; echo "== software"; python3 --version; python3 -c "import venv, ensurepip; print('venv ok')" 2>&1 | tail -1
(module avail 2>&1 | grep -iE "cuda|conda|python|torch" | head -20) || true
echo; echo "== model folders"
timeout 60 find / -maxdepth 7 -type d \( -iname "*Qwen3-8B*" -o -iname "*Qwen3-Embedding-0.6B*" \) -not -path "/proc/*" 2>/dev/null | head
echo; echo "== download sites from the login node (000 = blocked)"
for u in https://github.com https://raw.githubusercontent.com https://huggingface.co https://zenodo.org https://pypi.org https://download.pytorch.org https://imr.ciirc.cvut.cz; do
  echo "$(curl -s -o /dev/null --max-time 15 -w '%{http_code}' "$u")  $u"
done
echo; echo "== GPU and internet on a compute node (waits up to 60 s)"
timeout 60 srun --immediate=50 --gres=gpu:1 --time=00:02:00 ${PARTITION:+--partition=$PARTITION} bash -c \
  'hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; timeout 20 python3 -c "import urllib.request as u; print(\"internet\", u.urlopen(\"https://zenodo.org\", timeout=15).status)" 2>&1 | tail -1' 2>&1
