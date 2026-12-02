#!/usr/bin/env bash
# Keep one owner throughout authenticated data preparation, two fits and replay.
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
work="$root/artifacts/e66_full_corpus"
mkdir -p "$work"
exec 7>"$work/owner.lock"
flock -n 7
exec 8>"$root/artifacts/ilm_gpu0.lock"
flock -n 8
exec 9>"$root/artifacts/e66_workstation/owner.lock"
flock -n 9
exec >>"$work/owner.log" 2>&1
trap 'printf "%s exit %s\n" "$(date -Iseconds)" "$?"' EXIT
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
date -Iseconds
python3 -c 'import torch; assert torch.cuda.is_available() and "4090" in torch.cuda.get_device_name(0); print(torch.cuda.get_device_name(0))'
python3 -u -m scripts.prepare_e66_full_corpus
for arm in plain mixer; do
    if [[ -s "$work/$arm/complete" ]]; then continue; fi
    if [[ ! -s "$work/$arm/wall-start.txt" ]]; then date -Iseconds > "$work/$arm/wall-start.txt"; fi
    date -Iseconds > "$work/$arm/wall-start-latest.txt"
    python3 -u scripts/gpu/train_with_memory.py --mode "$arm" --train "$work/train.txt" \
        --heldout "$work/heldout.txt" --tokenizer "$work/tok" --out "$work/$arm" \
        --hidden 512 --layers 8 --hours 2 --train-tokens 0
    date -Iseconds > "$work/$arm/complete"
done
python3 -m scripts.finish_e66_full_corpus
