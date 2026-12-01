# E70: the learner as developed on 1 December, over the baseline's whole text: the slice and the join (registered protocol)

Registered 1 December 2026, before the test script was written and before it was run. E68 and E69, which test two of its parts, were running and none of their numbers on the measured stretches had been seen.

## Observation

E65's token learner read all 298.7 million tokens of MiniMind's pretraining text that stand before the held-back slice and reads the slice at 3.104 bits per character; MiniMind, trained on all of it, at 2.335. The diagnostics of that day ([first principles, sections 7f and 7g](first_principles_of_efficient_language_learning.md)) located the gap: part is the learner's memory, which overflows at this scale; the rest is made 16 to a few hundred tokens back, where only a sense of the passage can help.

## The change: the learner's settings for a large text

Three parts, each developed on the first 2²⁴ tokens of the same stream and none on the slice:

1. **The memory used better:** compact cells with admission (`compact=2`) and the table layout of E68 (four times the cells for the views of the last 2 to 5 tokens, a fourth for every view that joins a mark with the last tokens). Registered on its own as [E68](memory_used_better_protocol.md).
2. **The passage superposed:** the last 16 different content tokens of the passage, each saying how the questions have been answered after passages in which it stood, added in the exponent (`bag=16, bag_bits=24`). Registered on its own as [E69](passage_superposed_protocol.md).
3. **How the passage began:** views of the first and second token of the passage being read, alone and with the last tokens (`opening=`: the first; the first with the last token; the first two; the first two with the last token; the first with the last two). In development −0.049 bits per token alone and −0.037 on top of the superposition.

In development (tables a sixteenth of E65's) the first two together gave −0.415 bits per token by 16 million tokens. Everything else is as in E65's token pass: MiniMind's 6,400 tokens as signs, their code by company built from the first 6.5 million tokens, E64's views and steps for Chinese, E65's table sizes (2²⁴ and 2²⁶ cells a view before the layout), the stream `data/e65/tokens.raw` (298,838,002 tokens: the text up to the end of the slice), one pass, every token predicted before it is learned from. With all three options off the library is bit-identical to the one that ran E64, E65 and E67.

## One arm, against E65's token learner

| | E65's token learner (done) | E70 |
|---|---|---|
| Settings | E64's for Chinese | the same with the three parts above |
| Memory | 5.1 GB | 5.6 GB of tables |

## Measures

1. **The slice** (`test_own.txt`, 262,145 characters, 184,243 tokens, in place at the end of the stream): bits per character.
2. **Joined with MiniMind** on the slice, token by token, the learner's share chosen on the 262,144 characters before the slice from the same grid as E65; the gain over MiniMind alone, with a 95% interval over blocks of 512 tokens.
3. **The stretch:** bits per token over the 2²⁵ tokens that end where the development text begins, the difference to E65's learner taken token by token (as in E68).
4. **Cost:** CPU-seconds of the pass and peak memory.

The slice is not fresh: E64, E65 and E67 read it and the diagnostics were made on it; nothing was chosen on it. MiniMind was trained on it.

## Predictions

1. The slice is read at 2.90 bits per character or below.
2. It is still at least 0.3 above MiniMind (2.635 or above): this learner does not reach the baseline.
3. Joined with MiniMind it gains at least 0.04 bits per character more than E65's token learner does.
4. On the stretch it is at least 0.30 bits per token below E65's learner, the interval excluding zero.
5. Cost: at most 1.6 times the CPU-seconds of E65's token pass (11,489) and at most 7.5 GB at the peak.

## Decision

If 1 and 4 hold, these become the library's settings for a large text in Chinese, and the learner given to a network as its memory in the graphics-card tests (E61, E66) is this one. If 1 fails, the parts that E68 and E69 confirm are kept and the rest stay options.

## What is not done

No setting is changed after any number of this test is seen. The three parts are not told apart here; E68 and E69 do that for the first two. A writing demonstration from the finished learner is made separately and is not measured.

## Running

`python3 -W ignore scripts/e70_best_learner_at_scale.py run` (resumes from `data/e70/state`, saved every 2²⁶ tokens), then without an argument to assemble `references/evidence/e70_best_learner_at_scale/result.json`. It needs E65's assembled result (for MiniMind's bits on the development text).
