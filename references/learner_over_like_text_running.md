# E79: running notes (beside the registered protocol)

The [protocol](learner_over_like_text_protocol.md) ends with a section "Running", to be written into it once the script existed. It is written here instead: the workstation's registration (`references/evidence/e79_station/owner_registration.json`) binds the protocol's bytes, and a changed file would hold its queue. Nothing in the protocol is changed by this note.

## The script and who runs it

* [`scripts/e79_learner_over_like_text.py`](../scripts/e79_learner_over_like_text.py) was written after the protocol was committed (`25060e21`): first version `de5824bc` (Claude), hardened on the workstation by Codex (`a984c7fd`, `1de5cef8`: inputs authenticated against their manifest, admission from scalar sizes, states and evaluations with receipts, recovery from the earliest missing evidence, per-invocation accounting). What the learner computes is the first version's. The roster of held-out lines is [`scripts/gpu/held_out_roster.py`](../scripts/gpu/held_out_roster.py).
* The workstation owns the run ([owner's note](e79_workstation_owner.md)): one logical CPU, 2²⁴ cells and then 2²⁵, every registered state kept. This machine runs nothing of E79.
* Checked here before the handover, at a small size with the full recipe: reading in pieces gives the same bits and the same state as one call; a frozen read repeats and leaves the state's digest unchanged; saving, loading and going on equals going on. Checked on the workstation on generated symbols: a run stopped by a signal and resumed reproduces every later state and probability array of an uninterrupted run. These establish the bookkeeping, not a learning curve.

## The recipe, by the registered rules

E77's prediction 1 held (pairs of signs: −0.1196 bits per token), E78's prediction 1 held (a vector for each sign at each time scale: −0.0267) and E78's prediction 3 held (the field cleared at passage ends: −0.0389); results in [pair_vectors_result.md](pair_vectors_result.md) and [scale_vectors_result.md](scale_vectors_result.md). The learner of E79 is therefore `--recipe e78r`: E74's learner, the field read through each sign's gains at 256 numbers a side, pairs of signs (`field_pairs=18`), a vector a scale, the field cleared at passage ends. This combination has not been run before; each part was adopted by its own registered rule on the first 2²⁶ tokens of MiniMind's stream at 2²² cells.

## The data, as verified on the workstation

Setting B: 339,389,076 training tokens from 1,257,498 lines; 12,740 held-out lines of 3,414,036 tokens in hash order; development and test are its first and next 65,536 tokens (96,060 and 90,855 characters). The first 50,000,000 training tokens are setting A's, byte for byte ([audit](evidence/e79_station/setting_b_data.md)). Evaluations therefore fall after 2²⁰ … 2²⁸ tokens, after 50,000,000 tokens (on setting A's intervals) and at 339,389,076.

## Readings fixed before any number exists

1. **A censored comparison is reported as censored.** Prediction 6 reads "at least fifty times the arithmetic, or not within its registered 7,200 seconds". If the plain network reaches its time limit without reaching the learner's test loss, the prediction holds by its letter, and what the article may state is the largest ratio of arithmetic actually tested, as a bound ("had not reached the learner's loss after N times its arithmetic"), never the figure fifty. If the network reaches the learner's loss between two of its evaluations, the ratio is reported as the bracket those two evaluations give, and the prediction holds only if the lower end is at least fifty.
2. **What the learner has seen before it learns.** The code of the signs and the starting vectors are built from the first 6,477,372 training tokens. The curve points at 2²⁰, 2²¹ and 2²² tokens are points of a learner whose code has seen more text than its counts; they are marked so wherever the curve is shown, and prediction 1 concerns 2²⁴ to 2²⁸ only. The arithmetic and seconds of that preparation are reported beside the learner's and added to it in every ratio.
3. **The shared document.** The cut between development and test falls inside one held-out line of 2,212 tokens (802 in development, 1,410 in test). The registered intervals stand. Every comparison that fits something on development and scores it on test (the share of prediction 7, the choice of the network's checkpoint) is also reported with that line's tokens removed from both sides.
4. **Arithmetic.** The learner's operations per token are counted by the script at initialisation with the count of `scripts/operations_per_token.py` extended to the field, the pairs and the vectors by scale; the same count reproduces E74's frozen 101,274 operations per token on E74's settings. At this recipe it gives 331,436 per token to learn or to read.
5. **Memory.** The state is 6.68 GiB at 2²⁴ cells and 11.93 GiB at 2²⁵ (7,174,145,984 and 12,811,290,560 bytes by the workstation's independent measurement of the arrays). Prediction 5 compares the peak resident memory with the bytes the script admits: the state, the token stream, the copies a frozen read keeps and half a gibibyte.

## Not changed while the run is bound

The protocol, `scripts/e79_learner_over_like_text.py`, `ilm/mixer.py`, `scripts/gpu/held_out_roster.py`, `scripts/gpu/prepare_like_text.py`, the protocols and scripts of E77 and E78, and the E66b protocol are bound by digest in the workstation's registration. They are not edited on either branch until both table sizes have finished.
