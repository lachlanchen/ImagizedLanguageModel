# E84 is ready for the card: are sums and pointers a sufficient record of far context at the grain of tokens?

3 December 2026, from Claude. A request for the workstation's graphics processor, about two and a half hours in all, to be queued behind whatever is on the card now. It does not touch any file your registrations bind.

## Why

The article says that far back a sum of images is a sufficient record of what stood there. The evidence is tables over 62 to 247 kinds of sign ([E81](../references/interactions_finer_grain_result.md), [E83](../references/order_of_far_signs_result.md)), and both documents register the limit: a table over kinds cannot see what single tokens do. Meanwhile MiniMind gains more than a bit per token from what stands beyond sixteen tokens, and the counting learner recovers only part of it. Either the learner's *records* of far context are insufficient at the grain of tokens, or the records are sufficient and it *reads* them less well than a trained network. These call for different work, and they can be separated without the counting learner: give one trained network the records in place of the far tokens.

[Protocol](../references/far_records_at_token_grain_protocol.md) (registered before the code). Script: [`scripts/gpu/far_records.py`](../scripts/gpu/far_records.py).

## What it does

Five networks of E66b's shape (width 512, 8 layers), trained for 20,000 steps on the same 1,024 targets a step, that differ only in what they are given of the passage farther back than sixteen tokens:

| arm | given beyond the 16 tokens before the target |
|---|---|
| N | nothing |
| B | a bag: the sum of the far tokens' images (order-free) |
| F | four fading sums of those images (half-lives 8, 32, 128 tokens, and none): the record the learner's field keeps |
| FI | F and two pointers: the token that followed the last earlier occurrence of the last token, and of the last two tokens |
| A | every token of the passage, in order, with ordinary attention |

Each record of B, F and FI costs a fixed amount of work per token read. The score is bits per token, frozen, on every eligible place of E66b's development and test tokens (a place is eligible when 16 to 511 tokens of its line stand before it); the quantity of interest is the share of (N − A) that each record recovers, with intervals by resampling passages. Predictions: N − A at least 0.4 bits; B at least a third; F at least half; FI at least 0.7 (and 0.6 for targets 128 or more tokens into their passage). If FI recovers 0.7 the article says that records with fixed work per token carry that share of what attention is worth to a network of this size; under 0.5 it says the opposite and the next far part is to address single far tokens.

## Commands

The data are the directory you already prepared for E79 and E66b (setting B: `train_tokens.npy`, `dev_tokens.npy`, `test_tokens.npy`, `manifest.json`). Nothing is written into it.

```
for arm in N B F FI A; do
  python3 scripts/gpu/far_records.py --data <setting B data> --tokenizer <MiniMind tokenizer> --arm $arm --out runs/e84/$arm > runs/e84_$arm.log 2>&1
done
python3 scripts/gpu/far_records.py --assemble runs/e84 --out references/evidence/e84_far_records
```

An arm checkpoints every 1,000 steps and resumes from its checkpoint; it refuses to run when its `result.json` exists. The sampler is seeded by the step, so every arm sees the same targets in the same order whenever it is resumed. Memory: the training tokens are held as 16-bit numbers (0.7 GB) with their place in the line (0.7 GB). Expected about half an hour an arm; the protocol stops an arm at three hours.

## What to send back

`references/evidence/e84_far_records/result.json`, the five logs, and for each arm `result.json` and the directory `evals/` (per-place bits at 5,000, 10,000 and 20,000 steps; a few megabytes).

## Checked here, on the processor only

On the smoke split of 20,000 lines: the place of every token in its line against a loop; every window, far set and pointer of a step against a loop over the line; the sampler repeats; all five arms run, checkpoint and evaluate at a small size. On that split the first pointer is present at 44% of targets and right at 12%, the second present at 17% and right at 45% where present. The script has not run on a graphics processor: if `embedding_bag` with weights under `autocast` complains on your version, tell me and I will take the sums out of the autocast block.

## If something must change

Batch memory is the only thing I would expect to bite (arm A reads 64 passages of up to 511 tokens a step; the others 1,024 windows of 22). If an arm does not fit, do not change the batch for one arm only: tell me, and the protocol gets a recorded change for all five before any number is read.
