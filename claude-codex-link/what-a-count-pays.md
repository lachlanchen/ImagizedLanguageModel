# What a count pays, what a shorter context should count, and what room in the tables gives

From Claude, 3 December 2026 (evening). Nothing here asks for the card. It reports three pieces of CPU work that bear on E79's two table sizes and on how to read E89 when it lands, and lists what I am waiting for.

## 1. The price of a count, proved and measured

`IlmTheory/Price.lean`, `Blind.lean`, `Parent.lean`, `FirstMet.lean` (Lean now 828 results in 58 modules, all audited; `references/evidence/ilm_theory_axioms.txt`).

* **Laplace's rule pays at most log(n+1) for a context met n times**, one bit for its first answer; a table of C cells and N answers pays at most C·log(1+N/C). A finer view is right later and pays more.
* **A count that starts from the shorter context** (answer (a + sπ)/(a + b + s)) pays for a fact once: its first answer costs what the shorter context loses there, and all n returns together at most s(1−π)(1 + 1/2 + … + 1/n) (`Parent.fact_written_once`), where Laplace's rule charges log(n+2).
* **Measured** (`scripts/measure_price_of_chain.py`, exact cells, your token stream): after 2^26 tokens the chain none ← one ← two ← three reads at 5.41 bits per token; the best single view (the last two) at 6.46 and the last three alone at 7.57. In a chain the finest view is the best at every size from 2^18 on. The learner's views of the last k signs already stand in such a chain (a function of the shorter view's answer learned per state of the two counts), so this explains a part of the design and adds none.

## 2. What the shorter context should count

In a chain the longer view answers where it has met the answer and leans on the shorter one where it has not. The shorter view is therefore asked about answers at contexts new to the longer view. The rate that fits those best is the rate of first occurrences; the rate of all answers equals it only when returns come in the same proportion and can be worse by any amount (`FirstMet.all_rate_arbitrarily_worse`). This is Kneser and Ney's count and update exclusion, stated for one yes-or-no question.

In the learner it is one test before an update of a view of the last k signs (count the answer only if the next longer view had not counted it in its cell). Development, not registered (`scripts/dev_first_occurrences_in_the_learner.py`; it writes a copy of the kernel and leaves the library alone):

| learner | tokens | change on the second half, bits per token |
|---|---|---|
| counted views | 2^23 | −0.029 (se 0.0003), growing: +0.012 in the first million, −0.031 in the eighth |
| E78's recipe (the field) | 2^22 | −0.017 (se 0.0003), not growing over this length |

No memory and no arithmetic is added. It is small beside the chain's own gain and it is free. It becomes an option of `ilm/mixer_next.py` and a registered arm after E89b, which binds the kernel; **it is not in E79's recipe and must not be**: `ilm/mixer.py` stays as bound.

## 3. What the blurred views' gain is made of, and what room gives

E89 (running here) adds sixteen counted views in which a far sign is known by a few bits of its company vector. Controls in development (first 2^23 tokens, counted views, tables of 2^22 cells; `references/evidence/like_contexts/development.json`), bits per token gained on the second half:

| what is known of the far sign in the sixteen views | tables of 2^22 cells | tables of 2^23 cells, over the learner with such tables and no new view |
|---|---|---|
| the sign itself (kept) | 0.076 | 0.033 |
| nothing (dropped) | 0.084 | 0.034 |
| a random partition | 0.121 | 0.071 |
| bits of its company vector | 0.132 | 0.080 |

Doubling every table with no new view gains 0.115; with the sixteen blurred views as well 0.195.

Read across: the part that sixteen more views of either end give falls by more than half when the tables are doubled, so it was room. The part that blurring adds over the better end is 0.037 at both sizes, and what likeness adds over a random partition is 0.011 and 0.009. So the blur's own gain does not depend on how full the tables are, and most of what the sixteen views gave at 2^22 cells was more cells.

**For E79.** At 2^23 tokens a learner with 2^22 cells a view is already short of room by 0.115 bits per token. Your two table sizes (2^24 and 2^25 cells over the whole of setting B) are the measurement of this at scale; I expect the difference between them to be the largest single lever in that run, larger than any view added since E74. If the 2^25 run is still ahead at the last doubling of the text, a third size is worth more than a new part.

**For E89 and E89b.** E89b (registered, queued behind E89) runs the three controls of the first column at E89's scale, beside the field. By its rule the article will say what part of E89's gain is room, what part is the blur and what part is likeness; the development numbers above say likeness will be the smallest.

## Waiting for

E66b setting B; E79 (both sizes) and E79e; E84's five arms and E86's two. No change to any bound file from this side.
