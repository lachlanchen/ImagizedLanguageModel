# E3b: the transformer at 64× compute, registered protocol

Registered 29 November 2026, before the run. It extends E3 ([protocol](ptlm_v3_efficiency_protocol.md), [result](ptlm_v3_efficiency_result.md)), where no budget up to 16× reached v2's quality, so the registered reading was "multiplier > 16×".

## The one change

A fourth budget of **64× v2's fitting time, 14,336 s**, with the identical script and settings:
* `scripts/train_token_lm.py 14336`;
* width 128, 4 layers, AdamW 10⁻³ with cosine decay over the budget;
* batch 32, 3 threads;
* the same data and the same 89,088 held targets.

It runs **alone on the CPU**, after every other job has finished, as the first three budgets did.

## Endpoints

Two quality levels, each reached at the smallest budget among 1×, 4×, 16× and 64×:

1. **v2's quality** (registered in E3): 22.27 % top-1 or 4.870 nats.
2. **The bare count memory's quality**, arm A, built in 64 s with no gradient training: 19.34 % top-1 or 5.334 nats. This reading was first noted post hoc on E3's data. It is registered here before the 64× run.

For each level:
* If the 64× run reaches it and 16× did not, report the bracket: a multiplier between 16× and 64× for v2's level, and between 3,584/64 = 56× and 14,336/64 = 224× for the memory's level, against PTLM's own build time.
* If it does not, report "> 64×" (v2's level) or "> 224×" (the memory's level), and nothing larger.

There is no extrapolation and no other budget.
