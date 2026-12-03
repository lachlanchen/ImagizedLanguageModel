#!/usr/bin/env bash
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
run=artifacts/e66b_like_text/setting_B
mkdir -p "$run"
if [[ ${1:-} == --owner ]]; then
    exec >>"$run/owner.log" 2>&1
    exec scripts/with_ilm_gpu taskset -c 6 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$2" -u -m scripts.e66b_setting_b_owner
fi
session=ilm-e66b-setting-b
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "$session is already present"
    exit 0
fi
tmux new-session -d -s "$session" -n serial -c "$root" \
    bash scripts/run_e66b_setting_b.sh --owner "$(command -v python)"
