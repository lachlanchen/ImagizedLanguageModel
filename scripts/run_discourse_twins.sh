#!/usr/bin/env bash
# One resumable GPU owner; data preparation and the predecessor can finish first.
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
work="$root/artifacts/discofuse_paired_writer"
mkdir -p "$work"
exec 7>"$work/owner.lock"
flock -n 7 || { echo "This visual fit already has an owner"; exit 1; }
exec >>"$work/owner.log" 2>&1
trap 'printf "%s owner exit %s\n" "$(date -Iseconds)" "$?"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
echo "$(date -Iseconds) waiting for the verified million-pair optical corpus"
while [[ ! -s "$work/data/manifest.json" ]]; do
    if [[ -s "$work/preparation/exit-status" && $(cat "$work/preparation/exit-status") != 0 ]]; then
        echo "Data preparation failed; check the preparation log"
        exit 1
    fi
    sleep 30
done
python - <<'PY'
import json
from scripts.train_discourse_twins import DATA, digest
manifest = json.loads((DATA / 'manifest.json').read_text())
for file, expected in manifest['files'].items():
    if digest(DATA / file) != expected:
        raise ValueError(f'Dataset authentication failed for {file}')
print('Dataset verified', digest(DATA / 'manifest.json'), flush=True)
PY
echo "$(date -Iseconds) waiting for the shared ILM GPU lock"
exec 8>"$root/artifacts/ilm_gpu0.lock"
while true; do
    flock 8
    host_kib=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
    card_mib=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
    disk_kib=$(df -Pk "$work" | awk 'NR==2 {print $4}')
    if (( host_kib >= 48*1024*1024 && card_mib >= 20*1024 && disk_kib >= 48*1024*1024 )); then
        break
    fi
    flock -u 8
    sleep 60
done
date -Iseconds
free -h
nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv
for arm in ordinary paired; do
    python -m scripts.train_discourse_twins --arm "$arm"
done
for arm in ordinary paired; do
    if [[ ! -s "$work/$arm/evaluation/result.json" ]]; then
        python -m scripts.evaluate_discourse_twins score --arm "$arm" --device cuda
    fi
done
date -Iseconds
