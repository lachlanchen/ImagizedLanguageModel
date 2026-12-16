# Reading an uncertain glyph stream

[Derivation in Lean](../formal/ilm_theory/IlmTheory/VisualRuns.lean) · [Axiom report](evidence/visual_runs/axioms.txt) · [Implementation](../RadialSpacesLearning/equisymbol/visual_runs.cpp) · [Study design](../RadialSpacesLearning/evidence/stream-v1/visual-uncertainty/protocol.md)

A camera can localize a mark without knowing what it says. One ambiguity can affect a word in more than one position. For example, suppose each of three detected marks independently has probability one half of looking like A. The two opportunities to see AA share the middle mark. The probability that at least one matches is $1/4+1/4-1/8=3/8$. Treating the opportunities as independent gives $7/16$. A hard reading of all three gives either zero or one.

## Which features can we recover?

Fix the image and detector geometry. Let $p_i(g)$ be the conditional probability of the visual class $g$ at position $i$ on that page. Separate prompt positions are observed pictures. Make independent draws at different page sites, with a point mass on each detected space. This is a model of optical uncertainty. Neural predictions at neighboring sites can in practice share errors.

The first attention layer has two inputs. One is the **learned**, normalized embedding $e(g)$ at each site. It can be replaced by $\sum_g p_i(g)e(g)$. Averaging pixels and then applying the optical network would generally give another vector. The other input includes the presence of identical visual runs of lengths 1, 2, 4, 8 and 16 in the opposite field. There are two directions.

* For a page position $j$, let $D$ be the **distinct** observed runs of length $k$ in the question. A fixed random page window can equal only one member of $D$. Its matching probability is $\sum_{w\in D}\prod_{r<k}p_{j+r}(w_r)$. The theorem `any_word` requires uniqueness within that width. Extra occurrences of a word in the question do not increase the result.
* For a question position, the word $w$ is fixed. A page can contain it at several positions. Let $f_j$ be the probability that its first occurrence starts at $j$. Write $b=\max(0,j+1-k)$ and let $B$ contain the shifts $0<d<k$ for which $w_{r+d}=w_r$ for every $0\le r<k-d$. Then

$$
f_j =
\left(1-\sum_{i<b} f_i\right)\prod_{r<k}p_{j+r}(w_r)
-
\sum_{\substack{0\le i<j\\ j-i\in B}}
 f_i\prod_{r=k-(j-i)}^{k-1}p_{j+r}(w_r).
$$

The first term excludes earlier occurrences ending before the window. Every remaining earlier first occurrence overlaps it. If the patterns disagree on the common positions, the intersection has probability zero. Otherwise only the final $j-i$ marks still have to match. All earlier **first** events are disjoint. This gives `first_recurrence`. Sum over the allowed starts to obtain the probability of at least one hit by `hit_probability`. The implementation keeps a ring of 16 first-hit masses, computes longer windows from adjacent shorter ones and reuses the result for duplicate question patterns.

## What this buys the model

Both sets of marks are embedded before the first attention layer. Fixed field features, learned linear projections, additions, and reshaping into groups of four commute with expectation. Thus the projected feature mean has a useful exact property. For any feature coordinate $X$ under this law, with $b=\mathbb E X$, the extra expected squared cost of committing to $a$ is

$$
\mathbb E(X-a)^2-\mathbb E(X-b)^2=(a-b)^2.
$$

Summing the `input_cost` identity over coordinates prices a hard or partially averaged input. The guarantee stops at the first nonlinear contextual operation. In particular, the interval with largest probability after attention need not be the most likely answer averaged over random pages.

The [tests](../RadialSpacesLearning/tests/test_visual_runs.py) enumerate discrete pages, compare the full-width point case with the original eighteen features, and check long overlaps against a separate run-length chain. [Reader tests](../RadialSpacesLearning/tests/test_uncertain_page.py) also compare the complete interval logits in the certain case, with intact and erased questions. Twelve results were checked in Lean 4.12 with the project's Mathlib. The formal result concerns real arithmetic. It makes no calibration claim and does not verify machine precision, the camera, recognition quality or speed.
