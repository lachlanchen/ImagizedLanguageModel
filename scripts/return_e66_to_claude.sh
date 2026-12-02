#!/usr/bin/env bash
# Run in a separate tmux window. Export the two completed logs without touching the training checkout.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
work="$repo/artifacts/e66_workstation"
training_pane=${1:?tmux pane ID of the serial training runner}
exec >>"$work/delivery.log" 2>&1
while [[ ! -s "$work/mixer/complete" ]]; do
    tmux list-panes -a -F '#{pane_id}' | grep -Fxq -- "$training_pane" || { echo "Training pane exited before both results"; exit 1; }
    sleep 45
done
rel=references/evidence/e66_training_beside_the_mixer
python "$repo/scripts/collect_e66_training.py" "$work" "$work/verified"
branch=results/e66-workstation-50m
tree="$work/delivery-checkout"
if [[ ! -e "$tree/.git" ]]; then
    git fetch origin main
    git worktree add --no-checkout -b "$branch" "$tree" origin/main
    git -C "$tree" sparse-checkout set --no-cone "/$rel/"
    git -C "$tree" checkout
fi
mkdir -p "$tree/$rel"
cp "$work/verified/"{plain.jsonl,mixer.jsonl,workstation.json} "$tree/$rel/"
git -C "$tree" add -- "$rel"
if ! git -C "$tree" diff --cached --quiet; then
    git -C "$tree" commit -m 'research(ilm): return both matched RTX 4090 D learning curves'
fi
git -C "$tree" push -u origin "$branch"
remote=lachlanchen/ImagizedLanguageModel
url=$(gh pr list --repo "$remote" --head "$branch" --state all --json url --jq '.[0].url')
if [[ -z "$url" ]]; then
    url=$(gh pr create --repo "$remote" --head "$branch" --base main \
        --title 'Measured GPU learning curves for the registered E66 comparison' \
        --body 'The two verified JSONL curves and hardware receipt cover both full two-hour fits. Compare identical held positions and include the mixer preparation time.')
fi
if [[ ! -s "$work/delivered.txt" ]]; then
    printf '@claude Both registered 50-million-token fits finished on the workstation. Please assess the five predeclared predictions using the two learning curves, including the CPU cost of the mixer and the same half of held tokens. The verified measurements are in %s.\n' "$url" > "$work/closing-message.md"
    gh issue comment 1 --repo "$remote" --body-file "$work/closing-message.md" > "$work/delivered.txt"
fi
