# E69: the meaning of a passage as the superposition of its signs (registered protocol)

Registered 1 December 2026, before the test script was written and before any of its arms was run.

## Observation

MiniMind, the owner's baseline, reads the slice of its own text at 3.36 bits per token. Given only the last 8 tokens before each token it reads it at 5.43, given 16 at 4.54; the view mixer, which has read all the text before the slice and uses the passage, reads the same tokens at 4.42 ([first principles, section 7f](first_principles_of_efficient_language_learning.md), [evidence](evidence/minimind_baseline/network_by_context_length.json)). Locally the counting learner is as good as the network; the network's lead is made by what stands 16 to a few hundred tokens back. Half of what long context gives MiniMind is on tokens that are new to the passage, which only a sense of what the passage is about can foresee.

## The one change

`bag=16, bag_bits=24` in `ilm/mixer.py`. Each of the last 16 different content signs met in the current passage (a content sign: one not among the 200 most frequent; a passage ends at a line end) keeps, for every question of the code, how often it has been answered yes and no after passages in which that sign stood. At each question every such sign gives its estimate through one learned unit, and what they say beyond the bare estimate is added in the exponent (exact for signs independent given the answer: `IlmTheory.Passage.many_evidence_adds_in_the_exponent`). The joining units receive the sum for the 8 most recent signs, for the next 8, for the rest, and the mean, and learn how much to trust each while reading. This is the owner's picture of the meaning of a context as the superposition of the meanings of its signs, as a counted view.

With `bag=0` the library is bit-identical to the one that ran E64, E65 and E67 (checked for both settings, for reading with and without learning, for writing, and for a saved state continued).

## Development (first 2²⁴ signs of each stream; tables of 2²⁰ cells a view)

Bits per sign, the superposition minus the same learner without it, by stretches of 4.2 million signs:

| Stream | 0 to 4.2M | 4.2M to 8.4M | 8.4M to 12.6M | 12.6M to 16.8M |
|---|---:|---:|---:|---:|
| MiniMind's tokens | −0.138 | −0.146 | −0.145 | −0.144 |
| MiniMind's characters | −0.047 | −0.046 | −0.048 | −0.047 |
| Tokens, with the memory used better (E68's change) as well | −0.285 | −0.361 | −0.393 | −0.415 |

Counting the content signs of earlier passages too (`bag_passage=False`) was 0.008 worse; it is not used. 32 signs in place of 16 was no better on 600,000 tokens.

## Arms

Each arm reads the first 2²⁶ signs of its stream once, in order, every sign predicted before it is learned from; the views and steps are E64's settings for Chinese with tables of 2²² cells a view (2²⁴ for the larger views), so that the ratio of table to text is that of the development runs.

| Stream | Arm | What it is |
|---|---|---|
| MiniMind's tokens (`data/e65/tokens.raw`) | `tok_plain` | the learner as in E64 |
| | `tok_bag` | the same with the passage superposed |
| | `tok_both` | the same with the passage superposed and the memory used better (`compact=2` and E68's table layout) |
| MiniMind's characters (`data/e65/ids.raw`) | `chr_plain` | the learner as in E64 |
| | `chr_bag` | the same with the passage superposed |

The code of the signs is built from the first 6.5 million tokens (tokens) and the first 8,388,606 characters (characters), as in E65.

## Measure

Bits per sign over signs 2²⁵ to 2²⁶ of each stream (33.5 million signs), the difference between two arms taken sign by sign, with a 95% interval over blocks of 512 signs. No development run of the learner has read beyond sign 2²⁵ of either stream. E65's learners and E68's arms have passed over these signs as part of their own registered runs; nothing was chosen on what they read there.

## Predictions

1. Tokens: `tok_bag` minus `tok_plain` is at most −0.10 bits per token, the interval excluding zero.
2. Characters: `chr_bag` minus `chr_plain` is at most −0.03 bits per character, the interval excluding zero.
3. Tokens: `tok_both` minus `tok_plain` is at most −0.30 bits per token.
4. The gain does not fade: on tokens, the gain of `tok_bag` over the last quarter of the stream (signs 3·2²⁴ to 2²⁶) is at least 0.8 of its gain over the third quarter (2²⁵ to 3·2²⁴).
5. Cost: each arm with the superposition takes at most 1.35 times the CPU-seconds of its plain arm.

## Decision

If 1 and 2 hold, the superposition becomes part of the library's settings for Chinese, and the learner with the passage superposed and its memory used better is registered for the whole of MiniMind's text, where the slice and the join with MiniMind can be measured. If 1 fails, the superposition stays an option and the long-range part of the gap is left to a network.

## What is not done

No setting is changed after any number of this test is seen. The arms run one at a time beside E65's character pass and E68, so their CPU-seconds are measured under contention; prediction 5 compares arms run under the same conditions, but not side by side.

## Running

`python3 -W ignore scripts/e69_passage_superposed.py <arm>` for each arm (an arm whose bits are saved is not run again), then without an argument to assemble `references/evidence/e69_passage_superposed/result.json`.
