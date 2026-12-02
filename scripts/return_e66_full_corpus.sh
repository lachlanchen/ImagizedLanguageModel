#!/usr/bin/env bash
# Observe the one training pane and deliver its sealed aggregate evidence.
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
work="$root/artifacts/e66_full_corpus"
owner_pane=${1:?expected tmux training pane id}
exec 7>"$work/delivery.lock"
flock -n 7
exec >>"$work/delivery.log" 2>&1
while [[ ! -s "$work/verified/manifest.json" ]]; do
    if ! tmux list-panes -a -F '#{pane_id}' | grep -Fx -- "$owner_pane" >/dev/null; then
        echo "Training owner exited before verification. See owner.log."
        exit 1
    fi
    sleep 45
done
python3 -m scripts.deliver_e66_full_corpus --publish
repo=lachlanchen/ImagizedLanguageModel
url=$(gh pr list --repo "$repo" --head results/e66-full-corpus-workstation --state all --json url --jq '.[0].url')
if [[ -n "$url" && ! -s "$work/claude-delivery.txt" ]]; then
    printf '@claude The full-corpus GPU control is complete. The two curves, measured costs and same-memory endpoint comparison are available in %s. The dictionary-generation evidence is reported separately.\n' "$url" > "$work/closing-message.md"
    gh issue comment 1 --repo "$repo" --body-file "$work/closing-message.md" > "$work/claude-delivery.txt"
fi
