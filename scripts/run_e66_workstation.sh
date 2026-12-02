#!/usr/bin/env bash
# Run inside one persistent tmux session. Both conditions use one card serially.
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
work="$root/artifacts/e66_workstation"
mkdir -p "$work"
exec 9>"$work/owner.lock"
flock -n 9 || { echo "This comparison already has an owner"; exit 1; }
exec >>"$work/owner.log" 2>&1
trap 'printf "%s exit %s\n" "$(date -Iseconds)" "$?"' EXIT
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
if [[ ! -s "$work/input.json" ]]; then
    python -u scripts/prepare_e66_workstation.py "$work"
fi
for arm in plain mixer; do
    # A five-minute checkpoint resumes a partial run; completed arms stay closed.
    if [[ -e "$work/$arm/complete" ]]; then continue; fi
    date -Iseconds > "$work/$arm/wall-start-latest.txt"
    python -u scripts/gpu/train_with_memory.py --mode "$arm" --train "$work/train.txt" \
        --heldout "$work/heldout.txt" --tokenizer "$work/tok" --out "$work/$arm" \
        --hidden 512 --layers 8 --hours 2 --train-tokens 50000000
    date -Iseconds > "$work/$arm/complete"
done
