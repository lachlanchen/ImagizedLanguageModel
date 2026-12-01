# The experiment that needs a GPU

The machine this project was built on has four CPU cores and no GPU. The test that bears most directly on the goal, whether a network trained beside a one-pass memory learns faster than the same network trained alone, needs a network of real size, so it is prepared here to run unchanged on one consumer card. Protocols: `references/training_beside_memory_protocol.md` (E61, the count memory) and `references/training_beside_the_mixer_protocol.md` (E66, the view mixer, the stronger and lighter of the two).

## What you need

* Python with `torch`, `transformers`, `numpy`, and this repository (the count memory is `ilm.reader`; the view mixer is `ilm.mixer` and also needs `numba` and `scipy`).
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

# 4. the same network trained beside the view mixer (E66, protocol references/training_beside_the_mixer_protocol.md);
#    the mixer first reads the tokens once on one CPU core (about 20 to 40 minutes for 50 million tokens; 5 GB of RAM
#    whatever the number of tokens), then training starts
python3 scripts/gpu/train_with_memory.py --mode mixer  --train train.txt --heldout heldout.txt --tokenizer ./tok \
    --hidden 512 --layers 8 --hours 2 --train-tokens 50000000 --out runs/mixer
```

`--mixer-settings e70` gives the network the learner with the settings of E70 (compact cells, the passage superposed, how a passage began) in place of E64's; use it only once E70's result says these become the settings for a large text, and report it as a further arm beside the registered one.

`--train-tokens` caps the text the arms learn from, because the count memory of step 3 is held in RAM; 50 million tokens want roughly 32 GB. Lower it on a smaller machine and use the same number for every arm. The view mixer of step 4 has no such limit; steps 2 and 4 may be repeated with `--train-tokens 0` (the whole text; the mixer then takes a few hours on one core before training starts) and reported as a second pair.

If only two runs fit your time, run steps 2 and 4: the mixer is the better learner of the two memories ([E64](../../references/view_mixer_result.md)) and step 3 is optional.

Each run appends one line per evaluation to `runs/<arm>/log.jsonl`: seconds of training, tokens seen, and bits per character on the held-out text (for the memory arm: the network alone, the memory alone, and the two joined). Runs resume from their checkpoint if stopped.

## What to compare

At equal seconds of training: `bits_per_character.network` of the plain run against `bits_per_character.joined` of the memory run and of the mixer run. The protocol says in advance what would count as the memory helping and what would not.
