#!/usr/bin/env bash
# Run from the project checkout with the E79 Python environment active.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
work="$root/artifacts/e79_station"
session=ilm-e79-cpu
mkdir -p "$work"
exec 7>"$work/start.lock"
flock 7
if ! tmux has-session -t "=$session" 2>/dev/null; then
    tmux new-session -d -s "$session" -c "$root" bash -c \
        'exec "$1" -u scripts/e79_station_owner.py run >>artifacts/e79_station/owner.log 2>&1' _ "$(command -v python)"
fi
tmux list-panes -t "=$session" -F '#{session_name} #{pane_pid} #{pane_current_command}'
