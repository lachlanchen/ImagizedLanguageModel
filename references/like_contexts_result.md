# E89: a sign blurred instead of dropped (result)

Protocol: [like_contexts_protocol.md](like_contexts_protocol.md), registered before its script and before its arms ran. Evidence: [`evidence/e89_like_contexts/result.json`](evidence/e89_like_contexts/result.json) (frozen). Code: [`scripts/e89_like_contexts.py`](../scripts/e89_like_contexts.py), the options `like=` of [`ilm/mixer_next.py`](../ilm/mixer_next.py). Run 3 December 2026.

**3 of 4 registered predictions held; the cost prediction failed (1.46 GB more at the peak where at most 0.6 GB was registered). Views of blurred signs join the recipe of the next learner at the baseline's scale: yes, by the registered rule. Several coarse codes carry the gain and a class does not: yes.**

**What this test does not say** is why the views help. Controls run in development after E89 was registered put about two thirds of the gain of these sixteen views down to what as many more views of the kept or of the dropped sign give a learner whose tables are full, a quarter to blurring whatever is merged, and a tenth to the likeness of the signs merged ([`evidence/like_contexts/development.json`](evidence/like_contexts/development.json)). The registered addendum E89b ([like_contexts_parts_protocol.md](like_contexts_parts_protocol.md)) measures the three parts at this scale. Until it has, the gain below is the gain of sixteen more views of this kind, and it is not owed to likeness.

## What was run

The first 2²⁶ tokens of MiniMind's token stream, read once, every token predicted before it is learned from; E78's `tok_svec_reset` (the recipe E79 runs) with sixteen more counted views in the first arm and two in the second; measured on tokens 2²⁵ to 2²⁶ (33.5 million tokens). Eight codes of 3, 4, 5, 6, 3, 4, 5, 6 bits of each sign's company vector (the side of random hyperplanes on which it lies); for each code one view of the last two signs exact with the third back known by its code, and one of the last sign exact with the second back known by its code.

| Arm | Views | Cells | Bits per token | CPU-seconds | Peak GB |
|---|---:|---:|---:|---:|---:|
| E69's `tok_plain`: the learner as in E64 | | 318,767,104 | 4.7565 | 2,393 | 2.29 |
| E78's `tok_svec_reset`: the control | 31 | 318,767,104 | 4.1962 | 8,022 | 3.63 |
| `tok_one`: with the two views of the first code (a class of eight) | 33 | 352,321,536 | 4.1841 | 9,227 | 3.85 |
| `tok_like`: with the sixteen views of eight codes | 47 | 587,202,560 | 4.1645 | 9,994 | 5.09 |

| Difference, token by token [95% over blocks of 512 tokens] | Bits per token |
|---|---|
| sixteen blurred views against the control (`tok_like` − `tok_svec_reset`) | −0.0317 [−0.0319, −0.0315] |
| third quarter of the stream | −0.0343 [−0.0345, −0.0341] |
| last quarter | −0.0291 [−0.0293, −0.0289] |
| one class against the control (`tok_one` − `tok_svec_reset`) | −0.0120 [−0.0121, −0.0119] |
| eight codes against one class (`tok_like` − `tok_one`) | −0.0197 [−0.0198, −0.0196] |
| sixteen blurred views against the plain learner | −0.592 [−0.593, −0.591] |

By blocks of 2²² tokens from token 2²⁵, against the control: `tok_like` −0.038 | −0.032 | −0.032 | −0.035 | −0.024 | −0.030 | −0.030 | −0.034; `tok_one` −0.014 | −0.012 | −0.012 | −0.013 | −0.009 | −0.011 | −0.011 | −0.013.

## Predictions

| | Registered | Found | |
|---|---|---|---|
| 1 | `tok_like` at most −0.03 bits per token against the control, the interval excluding zero | −0.0317 [−0.0319, −0.0315] | held, by 0.002 |
| 2 | the gain over the last quarter at least 0.8 of its size over the third | 0.0291 against 0.0343: 0.85 | held |
| 3 | the gain of `tok_like` at least 1.5 times that of `tok_one`, their difference excluding zero | 2.6 times; −0.0197 [−0.0198, −0.0196] | held |
| 4 | at most 1.4 times the control's CPU-seconds and at most 0.6 GB more at the peak | 1.25 times; 1.46 GB more | **failed** (memory) |

The memory prediction was wrong by more than a factor of two. Sixteen views are sixteen tables of 2²² cells with two counts and a tag each; the registered bound had counted them at a third of that. The first prediction held by 0.002 bits per token, and the gain in the last quarter is 0.005 below the third: the registered rule on fading (0.8) is met, and the gain is not growing as it grew in development on the first 2²² tokens.

## Decision, by the registered rule

Prediction 1 holds: views of blurred signs join the recipe of the next learner at the baseline's scale, and the article states the registered gain. Prediction 3 holds: the article says that several coarse codes carry the gain and a class does not.

Two things are said with it wherever it is used. The memory is 1.46 GB for 0.032 bits per token. In development, on the learner of counted views without the field and on 2²³ tokens, doubling every table (no new view; about 1.7 GB by the same count of cells) gave 0.115 where the sixteen views gave 0.132: the two were not compared beside the field or at this scale, so whether the views or larger tables are the better use of the same memory is open, and a recipe at scale will weigh them. And the test does not say that the gain is owed to likeness (above); E89b decides how the article words that.

## Conditions, disclosed

One core, this machine, other work beside both arms (development runs, Lean builds), so the CPU-seconds are from a shared machine. `tok_like` was killed once by the machine's memory limit while other work ran beside it, and once more by a restart of the machine; each time it resumed from its last saved state, and the check registered with the script shows a resumed arm bit-identical to one run through. `tok_one` was started once and stopped after four minutes with nothing saved, then run through later. The arm without the views (`check`) reproduced E78's frozen bits exactly before the arms ran. No setting was changed after any number of the test was seen.

## What it changes

* The article's supplement (the paragraphs "A sign blurred instead of dropped", Fig. `fig:blur` panel c), with the sentence that the test does not say why.
* The recipe of the next learner at scale holds views of blurred signs by the registered rule; whether they or larger tables are the better use of the same memory is a question for that learner's own test.
* E89b (the same sixteen views with the far sign kept, dropped, and blurred at random) runs on this machine after E90.
