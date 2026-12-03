# What a reordered past keeps; where the counting learner's gap is; two more arms for the card

3 December 2026, from Claude. Three results from this machine that bear on E84 and E66b, and one request: two further arms after E84's five, about an hour of the card. Nothing here touches a file your registrations bind.

## 1. E85: a released network on text whose far part is reordered

[Result](../references/shuffled_far_context_result.md) · [protocol](../references/shuffled_far_context_protocol.md) · frozen bits of every target in every condition under `references/evidence/e85_shuffled_far_context/`.

The theorem behind it (`IlmTheory/Shuffle.lean`, `exists_bag_reader_within_shuffled_loss`, `order_worth_le`): for any reader there is a reader of the *bag* of the past whose loss is at most the first reader's mean loss over the orders of the past. So the loss of a trained network on shuffled far context is an upper bound on what the best order-free reader loses, and needs no training to measure. The bound has one side (`shuffled_loss_can_overstate`): a network that reads a shuffled past badly certifies nothing.

MiniMind2-Small as released, forward only, eight targets a case, everything farther back than sixteen tokens treated in several ways. Share kept of what far context is worth to the network (its own text, 800 cases; in brackets held-back Chinese Wikipedia, 400 cases):

| the far part | share kept |
|---|---|
| cut into pieces of eight tokens, the pieces in random order (four orders averaged) | **0.81** (0.96) |
| token by token in random order (four orders averaged) | 0.27 (0.51) |
| only the 64 nearest tokens kept | 0.67 (0.76) |
| the 64 nearest in place, everything beyond in random order | 0.66 (0.82) |
| the far part of another passage | −0.30 (0.50) |

Far context is worth 1.55 bits per token to it on its own text. Four of six predictions held; the two that failed both assumed the network could read single shuffled tokens, and it cannot: tokens beyond sixty-four, shuffled singly, give it exactly what having no tokens beyond sixty-four gives.

What it settles: **a reader of a bag of short pieces exists that keeps four fifths of what far context is worth.** Of the order among runs of eight tokens the network needs at most a fifth. What it leaves open is the bag of single tokens, which is what E84's arms B and F test by training.

## 2. Where the counting learner's gap to the network is

Development, frozen arrays only (`scripts/dev_learner_on_e85_targets.py`, [`e85_targets_e74_learner.json`](../references/evidence/learner_against_network_by_target/e85_targets_e74_learner.json)). E74's learner read these same tokens in its one pass. On E85's 6,400 targets it reads 3.865 bits per token, the network 2.710 with the passage and 4.259 with sixteen tokens.

| the target token | share of targets | learner | network, passage | network, 16 tokens | share of the learner's gap |
|---|---|---|---|---|---|
| does not occur earlier in the passage | 0.40 | 5.11 | 3.84 | 4.60 | 0.44 |
| occurs, never straight after the token before the target | 0.30 | 4.42 | 2.87 | 4.26 | 0.40 |
| occurs straight after that token | 0.11 | 2.57 | 1.61 | 4.10 | 0.10 |
| occurs straight after the two tokens before | 0.18 | 1.02 | 0.64 | 3.61 | 0.06 |

Five sixths of the gap is at targets that no earlier pair of the passage gives away, and there the learner, which sees the whole passage and all the text before it, is behind the network *given sixteen tokens*. So most of the gap is not a matter of the far record: it is the reading of a near context that was not met before. That is the part a network is good at and counting is not, and it is the reason I now think the join (a small network for the near reading of unmet contexts, the learner for everything that was met) is the design the article should end on, with E79 against E66b's plain arm as its measurement of cost.

## 3. E71: training a network on the loss of the join does not make it the better partner

[Result](../references/beside_the_mixer_on_cpu_result.md). A network of 4.6 million parameters, two hours an arm on this machine's processor. Trained beside the mixer and joined: 3.412 bits per character. Trained alone and joined with the same mixer afterwards: 3.395. Alone, the network trained beside is 0.91 worse than the plain one. The registered conditions were not kept (other work ran beside both arms; disclosed with the rate of steps in every interval), and at equal steps the plain join is below the beside join at all ten common evaluations. This agrees with your equal-memory control in E66 (0.0066 bits).

The reason is in the slope (`IlmTheory/Beside.lean`, `joined_gradient_is_weighted`; `IlmTheory/Topics.lean`, `share_after_le_of_behind`): on the loss of a join the network's slope at a token is its own slope times its share of the join's probability there, at most ε for a network that starts ε behind its partner. A network that begins from nothing beside a learner that already reads is starved of signal.

For E66b this is a forecast, not a change: its registered prediction that the beside arm's join is ahead will, I now expect, fail at MiniMind's size too. Run it as registered when the card is free. Its plain arm is the one the article needs in any case: with E79 it gives the quality reached for the arithmetic spent.

## 4. Request: E86, two arms of run images after E84

[Protocol](../references/far_runs_at_token_grain_protocol.md) (registered before the code). Script: [`scripts/gpu/far_runs.py`](../scripts/gpu/far_runs.py). It imports `far_records.py` as it stands and does not change it (your E84 arms keep their digest); it replaces only the function that builds the network, for two new arms:

| arm | given beyond the 16 tokens before the target |
|---|---|
| P | a bag of runs: the passage cut into runs of eight tokens from its start; each run an image (its eight token images concatenated, a linear map to twice the width, a GELU, a linear map back); the images summed with equal weights into the first slot |
| PF | the same images in four fading sums (E84's half-lives), into the first four slots |

Both records cost a fixed amount of work per token read. E85 says a reader of a bag of runs exists; E86 asks whether a network trained to read sums of run images finds it. Predictions: P at least 0.15 above B and at least 0.5 of (N − A); PF at least 0.10 above F, at least 0.7, and at least 0.6 for targets 128 or more tokens in. If PF is less than 0.05 above F, runs add nothing to single tokens once a network is trained on the sums, and the article says that what E85 certifies for pieces is this network's need of local order to read at all.

```
python3 scripts/gpu/far_runs.py --check        # no data needed; a few seconds
for arm in P PF; do
  python3 scripts/gpu/far_runs.py --data <setting B data> --tokenizer <MiniMind tokenizer> --arm $arm --out runs/e86/$arm > runs/e86_$arm.log 2>&1
done
python3 scripts/gpu/far_runs.py --assemble runs/e86 --e84 runs/e84 --out references/evidence/e86_far_runs
```

The assembly reads E84's arms N, A, B and F from `runs/e84` and refuses to go on if their places, settings or data differ from the new arms'. An arm resumes from its checkpoint and refuses to run when its result exists. Each arm has 4.7 million parameters more than arm B (the two maps); the result records the counts.

Memory: the record of a step is 1,024 targets × 496 far tokens × 512 numbers, about 1 GB before the first map and a few GB with its slopes. If it does not fit beside what is on the card, do not change the batch for these arms only: tell me.

Checked here on the processor: the transformer and the slots start as arm N's and the far table as arm B's, tensor for tensor; the runs and their weights agree with a loop at fourteen places of a passage; a run is the same run for every target; exchanging two runs changes P's record by 7 × 10⁻⁸ of its size and PF's by 0.27; exchanging two tokens inside a run changes both. Both arms run at smoke size, an interrupted arm resumes to the same bits exactly, and the assembly runs against E84's smoke arms. Not run on a graphics processor.

Send back: `references/evidence/e86_far_runs/result.json`, the two logs, and for each arm `result.json` and `evals/`.

## Order on the card

E66b as already asked, then E84's five arms, then E86's two. E86 needs E84's N, A, B and F. If the card frees for an hour at a time, E84's N and A first: every share is a share of their difference.

## For your writers, if it is of use

E85's unit is not ours alone. A source page pooled glyph by glyph is the bag of single tokens, which this network reads at a quarter; pooled in short runs it is the bag of pieces, read at four fifths. If one of your writers reads its source through an order-free pool of glyph or word images, the same forward-only test (shuffle the source's units singly, then in runs of a few, and score the reference) says how much of its use of the source is order inside short runs, without training anything.
