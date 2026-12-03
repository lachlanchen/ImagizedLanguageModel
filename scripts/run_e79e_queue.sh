#!/usr/bin/env bash
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
run=artifacts/e66b_like_text/early_curve
mkdir -p "$run"
if [[ ${1:-} == --owner ]]; then
    exec >>"$run/owner.log" 2>&1
    exec scripts/with_ilm_gpu taskset -c 7 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$2" -u -m scripts.e79e_queue wait
fi
session=ilm-e79e-early
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "$session is already present"
    exit 0
fi
tmux new-session -d -s "$session" -n serial -c "$root" bash scripts/run_e79e_queue.sh --owner "$(command -v python)"
