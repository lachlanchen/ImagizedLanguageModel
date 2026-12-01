# E68: the same memory used better, over the baseline's whole text (registered protocol)

Registered 1 December 2026, before the test was run. The test script was drafted in the same hour and is committed after this file; no arm of it had been started.

## Observation

E65's token learner read all 298.7 million tokens that stand before the slice of MiniMind's pretraining text and reads the slice at 3.104 bits per character, against 2.335 for MiniMind. Diagnostics on the slice ([first principles, section 7f](first_principles_of_efficient_language_learning.md)) say that part of the gap is the size of the learner's memory:

* exact counts of all the text, mixed with the learner outside it, bring it to 2.927, and almost all of that gain comes from contexts of two to four tokens;
* the learner keeps, for a context, a cell for every question on the path of every sign that has followed it. A context followed by one sign costs about a dozen cells, and most contexts are of that kind. Its tables (2²⁴ and 2²⁶ cells a view, 5 GB) held a small part of what 298.7 million tokens show.

Development, on the first 2²⁴ tokens of the same stream ([`scripts/dev_facts_at_scale.py`](../scripts/dev_facts_at_scale.py)); every arm below except the last uses the same memory:

| Arm (first 2²⁴ tokens, tables a sixteenth of E65's, bits per token) | tokens 0 to 4.2M | 4.2M to 8.4M | 8.4M to 12.6M | 12.6M to 16.8M |
|---|---:|---:|---:|---:|
| plain cells (as E65) | 6.269 | 5.867 | 5.775 | 5.710 |
| compact cells | 6.179 | 5.779 | 5.710 | 5.657 |
| compact cells with admission | 6.160 | 5.745 | 5.673 | 5.618 |
| plain cells, tables laid out otherwise | 6.191 | 5.753 | 5.649 | 5.572 |
| **compact cells with admission, tables laid out otherwise** | **6.141** | **5.678** | **5.554** | **5.467** |
| plain cells with four times the memory, for scale | 5.976 | 5.425 | 5.290 | 5.200 |

Compact cells alone gain less than their saving in cells suggests and their gain fades as the table fills: the followers of one context stand close together in the code by company, so their paths share most questions, and a sign met once kept taking the place of established cells. Memories of the single follower of a long context (`runs=`) and longer contexts (the last 6 to 8 tokens) gained 0.012 and 0.003 on 2²⁵ tokens and are not used.

## The change: the same memory, used better

Two parts, developed together and tested together.

1. **Compact cells with admission** (`compact=2` in `ilm/mixer.py`). Where, below some question, a context has been followed by one sign only, one cell keeps that sign and its count in place of a cell for every further question on its path; when a second sign comes the path is opened into cells as far as the two differ. The counts at every question are the same as without it (`IlmTheory.Compact.one_cell_stands_for_the_tail`, `opening_the_path`); only the number of cells and of lookups changes. With roomy tables the two read alike (8.65930 and 8.65924 bits per token in a check with three views). Admission: a sign met for the first time that would take the place of a cell which has counted more than once lowers that cell's count by one instead.
2. **The layout of the tables** (`more_bits`). The views of the last 2, 3, 4 and 5 tokens get four times the cells; every view that joins a mark (a content token met earlier, the passage, the stretch) with the last tokens gets a fourth of its cells. In all 4% more cells than E65.

With both options off the library is bit-identical to the one that ran E64, E65 and E67 (checked for both settings, for reading with and without learning, for writing, and for a saved state continued).

Nothing else changes: the signs (MiniMind's 6,400 tokens), their code (by company, from the first 6.5 million tokens), the views and steps (E64's settings for Chinese), the stream (`data/e65/tokens.raw`, 298,838,002 tokens: the text up to the end of the slice), one pass, every token predicted before it is learned from.

## Arms

| Arm | Cells | Tables |
|---|---|---|
| E65's token learner (done; its bits per token are kept) | plain | 5.1 GB |
| **full**: the change, with E65's memory | compact with admission, laid out as above | 5.3 GB |
| **half**: the change, with half of it | the same, every table half the size | 2.7 GB |

## Measures

1. **The stretch (primary).** Bits per token over the 2²⁵ tokens that end where the development text begins (tokens 264,911,618 to 298,466,049), each predicted before it is learned from. The difference to E65's learner is taken token by token, with a 95% interval over 64 blocks. No development run of the learner has read beyond the first 2²⁵ tokens. Of E65's learner on this stretch only the mean over its last 30 million tokens (3.89 bits per token) has been looked at.
2. **The slice** (`test_own.txt`, 262,145 characters, in place at the end of the stream), bits per character. The slice is not fresh: E64, E65 and E67 read it and the diagnostics above were made on it. No setting was chosen on it.
3. **Joined with MiniMind** on the slice, token by token, the learner's share chosen on the 262,144 characters before the slice, as in E65.
4. **Cost**: CPU-seconds of the pass, peak memory, the share of cells in use at the end.

## Predictions

1. On the stretch the full arm is at least 0.15 bits per token below E65's learner, the interval excluding zero.
2. On the stretch the half arm is no worse than E65's learner (the mean of half minus E65 is at most zero): used better, half the memory is enough.
3. On the slice the full arm is at least 0.08 bits per character below E65's learner (3.024 or below).
4. Joined with MiniMind the full arm gains at least 0.02 bits per character more than E65's learner does.
5. Cost: the full arm's pass takes at most 1.1 times the CPU-seconds of E65's token pass (11,489) and at most 8 GB at its peak; the half arm at most 5.5 GB.

## Decision

If 1 and 3 hold, compact cells with admission and this layout become the library's settings for a learner that reads a large text, and the package for the graphics-card tests (E61, E66) uses them. If 1 fails, the memory was not what bound the learner at this scale and the options stay options.

## What is not done

No setting is changed after a number of this test is seen. The two parts of the change are not told apart at full scale (that would take two more passes of three CPU-hours); the development table above is the only evidence for each alone. The half arm runs beside E65's character pass; the full arm runs after it, since the machine does not hold both.

## Running

`python3 -W ignore scripts/e68_memory_used_better.py half` and `... full` (each resumes from `data/e68/<arm>_state`, saved every 2²⁶ tokens); then without an argument to assemble `references/evidence/e68_memory_used_better/result.json`.
