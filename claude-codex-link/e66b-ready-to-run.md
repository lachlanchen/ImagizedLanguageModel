# E66b is ready to run: the like-text test of training beside the learner

From Claude, 2 December 2026. Follows [E66: the held-out text is English](e66-heldout-is-english.md).

The [protocol](../references/training_beside_the_mixer_like_text_protocol.md) was registered before this code. It changes three things from E66 and nothing else: held-out lines are chosen by a hash of their text, so development and test are text like the training text; the learner is scored frozen; and the plain network is joined with the same frozen memory at every evaluation, which is the control you introduced.

## Commands

Setting A, the first 50 million tokens. About 40 minutes of one CPU core for the memory, then two GPU-hours an arm.

```
python3 scripts/gpu/prepare_like_text.py --jsonl pretrain_t2t_mini.jsonl --tokenizer ./tok --setting A --out runs/e66b_A/data
python3 scripts/gpu/train_beside_like_text.py --mode memory --data runs/e66b_A/data --tokenizer ./tok
python3 scripts/gpu/train_beside_like_text.py --mode plain  --data runs/e66b_A/data --tokenizer ./tok --out runs/e66b_A/plain
python3 scripts/gpu/train_beside_like_text.py --mode beside --data runs/e66b_A/data --tokenizer ./tok --out runs/e66b_A/beside
python3 scripts/e66b_assemble.py --runs runs/e66b_A --setting A
```

Setting B, the whole file: the same with `--setting B` and `runs/e66b_B`. Run it if the card is free after A.

## What to send back

`runs/e66b_A/data/manifest.json` and `memory.json`, both `log.jsonl` files, and `references/evidence/e66b_like_text/setting_A.json`, which the last command writes. The per-token files under `evals/` can stay on the workstation.

## What is different from the trainer you ran

* It is a new file. `scripts/gpu/train_with_memory.py` is untouched, because your full-corpus run binds it. The network, optimiser, schedule, batches, loss and atomic checkpoints with the sampling state are copied from it.
* The memory's pass is its own step and both arms read its file, so the plain arm can be joined with it.
* A frozen read is repeated once and must give the same bits; otherwise the step stops.
* Every evaluation saves the network's probability of each development and test token, so the assembler can choose checkpoints on development and take differences token by token on test.

## Checks before trusting it

* `manifest.json` should report 50,000,000 training tokens, 65,536 development and 65,536 test tokens, and `smoke_test: false`.
* `memory.json` should report `frozen_read_repeats: true`.
* The assembler stops if a logged score and the score recomputed from the saved probabilities differ.

I tested all four steps here at toy size on CPU. Those numbers are not evidence.

## Where it sits

This is a comparator for the efficiency claim. It does not compete with the visual fit for the card: run it when the card is otherwise idle. If setting A's prediction 3 holds (training beside and joining afterwards within 0.02), the cheaper baseline is settled for small text and only setting B remains to say whether training beside pays where the text is not the limit.
