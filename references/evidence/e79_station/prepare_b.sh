#!/usr/bin/env bash
# Prepare the registered B arrays and roster serially; publish validated data only.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
b=artifacts/e66b_like_text/B
a=artifacts/e66b_like_text/A
station=references/evidence/e79_station
src=artifacts/e66_workstation/source.jsonl
tok=artifacts/e66_workstation/tok
stage="$b/.preparing"
mkdir -p "$stage"
exec 9>"$b/preparation.lock"
flock -n 9
exec >>"$b/preparation.log" 2>&1
trap 'printf "%s exit=%s\n" "$(date -Iseconds)" "$?"' EXIT
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 USE_TORCH=0
if [[ -s "$b/manifest.json" && -s "$station/setting_b_data.json" ]]; then
    echo "Published B already present; verifying without encoding"
    python "$station/verify_b.py" --data "$b" --receipt "$station/setting_b_data.json" --check
    exit
fi
input_sha=$(python -c "import json; print(json.load(open('$a/manifest.json'))['file_sha256'])")
tokenizer_sha=$(python -c "import json; print(json.load(open('$a/manifest.json'))['tokenizer_sha256'])")
printf '%s  %s\n' "$input_sha" "$src" "$tokenizer_sha" "$tok/tokenizer.json" | sha256sum -c -
if [[ ! -s "$stage/manifest.json" && ! -s "$b/manifest.json" ]]; then
    while true; do
        available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
        if (( available >= 53*1024*1024 )); then break; fi
        echo "$(date -Iseconds) queued available_kib=$available reserve=48GiB prep_allowance=5GiB"
        sleep 30
    done
    echo "$(date -Iseconds) preparing full registered setting B"
    /usr/bin/time -f 'prepare elapsed_s=%e max_rss_kib=%M' python -u scripts/gpu/prepare_like_text.py \
        --jsonl "$src" --tokenizer "$tok" --setting B --out "$stage"
fi
# A publication interrupted between renames is recovered from the exact staged files.
for name in train_tokens.npy dev_tokens.npy test_tokens.npy manifest.json roster.jsonl roster.json; do
    if [[ -f "$b/$name" && ! -e "$stage/$name" ]]; then ln "$b/$name" "$stage/$name"; fi
done
if [[ ! -s "$stage/roster.json" ]]; then
    /usr/bin/time -f 'roster elapsed_s=%e max_rss_kib=%M' python -u scripts/gpu/held_out_roster.py \
        --jsonl "$src" --tokenizer "$tok" --data "$stage"
fi
python "$station/verify_b.py" --data "$stage" --receipt "$stage/setting_b_data.json"
for name in train_tokens.npy dev_tokens.npy test_tokens.npy roster.jsonl roster.json manifest.json; do
    if [[ -e "$b/$name" ]]; then cmp -s "$stage/$name" "$b/$name"; else ln "$stage/$name" "$b/$name"; fi
done
if [[ -e "$station/setting_b_data.json" ]]; then
    cmp "$stage/setting_b_data.json" "$station/setting_b_data.json"
else
    ln "$stage/setting_b_data.json" "$station/setting_b_data.json"
fi
python "$station/verify_b.py" --data "$b" --receipt "$station/setting_b_data.json" --check
rm -f "$stage"/{train_tokens.npy,dev_tokens.npy,test_tokens.npy,manifest.json,roster.jsonl,roster.json,setting_b_data.json}
rmdir "$stage"
echo "$(date -Iseconds) PASS setting B data and roster"
