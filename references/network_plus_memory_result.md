# E60: a trained network and a memory written in one pass, on new material (result)

**By the registered bars the decision fails; the effect it was about is there. MiniMind's released network, unchanged, reads the held-back Chinese Wikipedia text at 5.959 bits per character; the memory written over Wikipedia in 62 CPU-seconds reads it at 6.124; joined with one share and no training step they read it at 5.230. That is 0.73 below the network and 0.89 below the memory, both with intervals far from zero, but the bar against the network was 0.8. Two of four predictions hold.**

[Protocol](network_plus_memory_protocol.md) · [frozen result](evidence/e60_network_plus_memory/result.json) · sums per window `evidence/e60_network_plus_memory/windows.npz` · code `scripts/e60_network_plus_memory.py` · theory `Layers.lean` (`whole_text_within_best_route`, `following_success_is_one_mixture`)

Test text: 196,572 characters, 229,056 of MiniMind's tokens in 448 windows of 512. The memory's one share, fitted on development text: 0.404. The memory is the better of the two on 42% of tokens.

| | bits per character |
|---|---|
| MiniMind2-Small, as released (25.8 million parameters) | 5.959 |
| Memory: counts, cache, induction, copy over 2²³ characters of Wikipedia, 62 CPU-seconds | 6.124 |
| Joined, one share | **5.230** |
| Joined, a share for each of 151 context cells | 5.210 |
| Joined, a share that follows success | **5.173** |
| The better of the two at each token (not a model) | 4.571 |

| Difference (bits per character) | |
|---|---|
| One share against the network | -0.729 [-0.765, -0.694] |
| One share against the memory | -0.895 [-0.941, -0.851] |
| Shares by context against one share | -0.020 [-0.024, -0.016] |
| Following share against one share | -0.057 [-0.062, -0.052] |

## Predictions, as registered

1. **Complementary (at least 0.8 below the network and 0.3 below the memory):** **fails**. Below the memory by 0.895; below the network by 0.729, short of 0.8.
2. **Context helps (at least 0.02):** **fails**, 0.0198.
3. **Following success helps (at least 0.05):** **holds**, 0.057.
4. **Headroom remains (at least 0.4):** **holds**, 0.60.

## Decision

* **A trained network and a memory written in one pass are complementary on new material:** no, by the registered rule, because prediction 1's bar against the network was missed.

## Reading

* The bars were set from the first quarter of the test text, on which the memory happened to do much better than on the rest (5.48 there, 6.12 here). The join is still below both parts by 0.73 and 0.89 bits per character. What failed is the size predicted, not the direction.
* Neither part is good alone on this text: the network was not trained on it, and the memory, cut into MiniMind's tokens, is worse than the same counts over characters (`models/reader_zh`, 5.405 on the whole test text). Together they are below both.
* The share that follows success is the best join, and its guarantee is proved: over any text it is within a constant of each route.
* 0.60 bits per character lie between the best join and choosing the better route at each token. A mixer that knows more about when each is right has that to gain.

## Limits

* One network, one text, one language. No training step is taken, so nothing here measures what training costs.
* The released weights are tuned for conversation and scored on plain text.
* MiniMind's weights and tokenizer are fetched from Hugging Face and are not in the repository.
