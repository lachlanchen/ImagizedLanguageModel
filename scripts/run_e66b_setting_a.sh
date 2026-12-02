#!/usr/bin/env bash
# Run Claude's matched-language comparator when the shared project card is free.
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
work="$root/artifacts/e66b_like_text"
data="$work/A"
tok="$root/artifacts/e66_workstation/tok"
case "${1:-}" in
    ""|--after-visual) ;;
    *) echo 'Usage: run_e66b_setting_a.sh [--after-visual]' >&2; exit 2 ;;
esac
exec 7>"$work/owner.lock"
flock -n 7
exec >>"$work/owner.log" 2>&1
trap 'printf "%s owner exit %s\n" "$(date -Iseconds)" "$?"' EXIT
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
if [[ -s "$work/setting_A.json" ]]; then exit 0; fi
exec 8>"$root/artifacts/ilm_gpu0.lock"
if [[ ${1:-} == --after-visual ]]; then
    previous="$root/artifacts/discofuse_paired_writer"
    echo "$(date -Iseconds) waiting for the two million-family visual fits and their raw evaluations"
    while [[ ! -s "$previous/paired/evaluation/result.json" || ! -s "$previous/ordinary/evaluation/result.json" ]]; do
        if flock -n "$previous/owner.lock" true; then
            if [[ -s "$previous/paired/evaluation/result.json" && -s "$previous/ordinary/evaluation/result.json" ]]; then break; fi
            echo "The visual training owner exited before completing both evaluations."
            exit 1
        fi
        sleep 60
    done
    python -c 'from scripts.return_discourse_training import read_results; read_results()'
    echo "$(date -Iseconds) visual outputs verified; waiting for the card and memory"
    while true; do
        flock 8
        host_kib=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
        card_mib=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
        if (( host_kib >= 48*1024*1024 && card_mib >= 20*1024 )); then break; fi
        flock -u 8
        sleep 60
    done
else
    flock -n 8 || { echo "Another ILM fit owns the card"; exit 75; }
fi
date -Iseconds
free -h
nvidia-smi -i 0 --query-gpu=name,memory.free --format=csv
python - <<'PY'
from pathlib import Path
from hashlib import sha256
import json, numpy as np, torch
from scripts.train_discourse_twins import ROOT
ram = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))
if ram < 48*1024**2 or not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 20*1024**3:
    raise SystemExit('Host or GPU memory unavailable for the registered fit')
if '4090' not in torch.cuda.get_device_name(): raise ValueError('Unexpected GPU')
work = ROOT / 'artifacts/e66b_like_text/A'
man = json.loads((work / 'manifest.json').read_text())
sealed = json.loads((ROOT / 'references/evidence/e66b_like_text/split_a.json').read_text())
if sealed['manifest'] != man or man['smoke_test']: raise ValueError('Unverified split')
for key in ('train','dev','test'):
    arr = np.load(work / f'{key}_tokens.npy', mmap_mode='r')
    if sha256(arr).hexdigest() != man['sha256'][key+'_tokens']: raise ValueError('Changed tokens')
PY
# The assembler expects a data directory immediately below its run directory.
run="$work/setting_A"
mkdir -p "$run"
if [[ ! -e "$run/data" ]]; then ln -s "$data" "$run/data"; fi
if [[ ! -s "$data/memory.json" ]]; then
    python -u scripts/gpu/train_beside_like_text.py --mode memory --data "$data" --tokenizer "$tok"
fi
python - "$data/memory.json" <<'PY'
import json, sys
if json.load(open(sys.argv[1]))['frozen_read_repeats'] is not True:
    raise SystemExit('Frozen memory replay failed')
PY
for arm in plain beside; do
    if [[ ! -s "$run/$arm/complete" ]]; then
        python -u scripts/gpu/train_beside_like_text.py --mode "$arm" --data "$data" --tokenizer "$tok" --out "$run/$arm" --threads 2
        python - "$run/$arm" <<'PY'
import json,sys,torch
from pathlib import Path
run=Path(sys.argv[1]); ck=torch.load(run/'checkpoint.pt',map_location='cpu',weights_only=False)
last=json.loads((run/'log.jsonl').read_text().splitlines()[-1])
if ck['trained_seconds'] < 7200 or ck['step'] != last['step']:
    raise SystemExit('The final training checkpoint is incomplete')
PY
        date -Iseconds > "$run/$arm/complete"
    fi
done
python scripts/e66b_assemble.py --runs "$run" --setting A --drop-dev-tail 36 --drop-test-head 38 --out "$work/setting_A.json"
