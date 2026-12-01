# The experiment that needs a GPU

The machine this project was built on has four CPU cores and no GPU. The test that bears most directly on the goal, whether a network trained beside a one-pass memory learns faster than the same network trained alone, needs a network of real size, so it is prepared here to run unchanged on one consumer card. Protocol: `references/training_beside_memory_protocol.md`.

## What you need

* Python with `torch`, `transformers`, `numpy`, and this repository (the memory is `ilm.reader`).
* MiniMind's tokenizer: the files `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` from `jingyaogong/MiniMind2-Small` on Hugging Face, in a folder (below: `./tok`).
* MiniMind's pretraining text `pretrain_t2t_mini.jsonl` from `jingyaogong/minimind_dataset`.

## Steps

```
# 1. the text: all `text` fields joined by newlines; the last 2,000,000 characters are held out
python3 - <<'PY'
import json
t = "\n".join(json.loads(l)["text"] for l in open("pretrain_t2t_mini.jsonl", encoding="utf-8"))
open("train.txt", "w", encoding="utf-8").write(t[:-2_000_000])
open("heldout.txt", "w", encoding="utf-8").write(t[-2_000_000:])
PY

# 2. the baseline: MiniMind2-Small's shape, trained alone for two hours
python3 scripts/gpu/train_with_memory.py --mode plain  --train train.txt --heldout heldout.txt --tokenizer ./tok \
    --hidden 512 --layers 8 --hours 2 --train-tokens 50000000 --out runs/plain

# 3. the same network trained beside the memory (the memory is written first, on CPU; its time is logged)
python3 scripts/gpu/train_with_memory.py --mode memory --train train.txt --heldout heldout.txt --tokenizer ./tok \
    --hidden 512 --layers 8 --hours 2 --train-tokens 50000000 --out runs/memory
```

`--train-tokens` caps the text both arms learn from, because the count memory is held in RAM; 50 million tokens want roughly 32 GB. Lower it on a smaller machine and use the same number for both arms.

Each run appends one line per evaluation to `runs/<arm>/log.jsonl`: seconds of training, tokens seen, and bits per character on the held-out text (for the memory arm: the network alone, the memory alone, and the two joined). Runs resume from their checkpoint if stopped.

## What to compare

At equal seconds of training: `bits_per_character.network` of the plain run against `bits_per_character.joined` of the memory run. The protocol says in advance what would count as the memory helping and what would not.
