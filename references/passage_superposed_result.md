# E69: the meaning of a passage as the superposition of its signs (result)

Protocol: [passage_superposed_protocol.md](passage_superposed_protocol.md), registered before the test script. Evidence: [`evidence/e69_passage_superposed/result.json`](evidence/e69_passage_superposed/result.json) (frozen). Code: [`scripts/e69_passage_superposed.py`](../scripts/e69_passage_superposed.py), the option `bag=` of [`ilm/mixer.py`](../ilm/mixer.py), the theorem `IlmTheory.Passage.many_evidence_adds_in_the_exponent`. Run 1 December 2026.

**2 of 5 registered predictions held. The superposition becomes part of the library's settings for Chinese: no, by the registered rule.**

## What was run

Five learners, each reading the first 2²⁶ signs of a stream of MiniMind's pretraining text once, each sign predicted before it is learned from, with E64's settings for Chinese and tables of 2²² cells a view. Measured on signs 2²⁵ to 2²⁶ (33.5 million signs, none read by any development run).

| Learner | Bits per sign, signs 2²⁵ to 2²⁶ | CPU-seconds | Peak GB |
|---|---:|---:|---:|
| tokens, as in E64 | 4.7565 | 2,393 | 2.3 |
| tokens, the passage superposed | 4.7024 | 2,775 | 2.4 |
| tokens, the passage superposed and the memory used better | 4.5725 | 2,458 | 2.4 |
| characters, as in E64 | 3.6074 | 1,760 | 2.4 |
| characters, the passage superposed | 3.5829 | 2,009 | 2.4 |

## The differences, sign by sign

| | Difference, bits per sign [95% interval] |
|---|---|
| Tokens: the passage superposed minus plain | -0.054 [-0.054, -0.054] |
| Characters: the passage superposed minus plain | -0.025 [-0.025, -0.024] |
| Tokens: the passage superposed and the memory used better, minus plain | -0.184 [-0.185, -0.183] |
| Tokens: the same, minus the passage superposed alone | -0.130 [-0.131, -0.129] |
| Tokens, third quarter of the stream | -0.057 [-0.058, -0.057] |
| Tokens, last quarter of the stream | -0.051 [-0.051, -0.051] |

By stretches of 4.2 million signs (from sign 2²⁵):

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tokens, superposed | -0.061 | -0.052 | -0.064 | -0.053 | -0.049 | -0.049 | -0.052 | -0.053 |
| Characters, superposed | -0.037 | -0.022 | -0.020 | -0.019 | -0.019 | -0.035 | -0.021 | -0.021 |
| Tokens, superposed and memory used better | -0.212 | -0.190 | -0.134 | -0.202 | -0.087 | -0.206 | -0.235 | -0.206 |

## The predictions

| | Prediction | Outcome |
|---|---|---|
| 1 | Tokens: superposed minus plain at most −0.10, the interval excluding zero | -0.054 [-0.054, -0.054]: **failed** |
| 2 | Characters: at most −0.03, the interval excluding zero | -0.025 [-0.025, -0.024]: **failed** |
| 3 | Tokens, with the memory used better as well: at most −0.30 | -0.184: **failed** |
| 4 | The gain does not fade: last quarter at least 0.8 of the third | 0.051 against 0.057: held |
| 5 | Cost: at most 1.35 times the plain arm's CPU-seconds | tokens 1.16 and 1.03, characters 1.14: held |

## What this says

* **The superposition helps, steadily, and less than development said.** On tokens it lowers the loss by 0.054 bits per token (about 0.04 per character), on characters by 0.025, with intervals far from zero and no fading; but the registered predictions, set from development, were twice to three times that, and they failed.
* **Why development overstated it.** The development arms read the first 2²⁴ tokens; this test measures tokens 2²⁵ to 2²⁶, further into the file, where the text differs and the learner without the view is already better (4.76 bits per token against 5.71 at the end of development). The table of the superposition kept 2²⁴ cells in both, so at four times the text it is four times as full. And what the content signs of a passage say is worth most while the learner knows least. A gain measured early in a stream is not a gain at scale; the next development runs are made at the scale of their test.
* **With the memory used better the two add up:** −0.184 bits per token together, of which −0.130 on top of the superposition. Most of the combined gain is the memory (E68 tests it alone at full scale).
* **The decision:** by the registered rule the superposition does not become part of the library's settings. It stays an option. E70, registered before this result, uses it with the memory used better and views of how a passage began, over the whole text; its predictions were set from the same development and may fail for the same reason.

## Disclosures

* The arms ran one at a time beside E65's character pass and E68, under contention; their CPU-seconds are comparable with one another only roughly.
* While the chain of arms ran the library gained further options (families of signs, words superposed, views of how a passage began, the class of a passage's meaning). Each was installed only after the library with it was checked bit-identical, with the option off, to the library before it, on both settings, with the passage superposed and with compact cells; so every arm ran the same computation it would have run without them.
* E70 combines this view with the memory used better and views of how a passage began, over the whole text; it was registered before any number of this test was seen.
