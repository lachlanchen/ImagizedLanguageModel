# Exact threshold lookup for pictured Egyptian dictionary spellings

For a previously unseen spelling, the closest FIT form is at distance $D$, measured in whole-sign insertions, deletions and substitutions. The pooled dictionary offers a set of forms with raw edition lemma IDs and witness addresses. A dictionary reading qualifies if its distance is strictly smaller than $D$ and every form tied at the global minimum carries the same single raw ID. An ID can qualify even if it never occurs in FIT. A conflict within one form is sufficient to retain the baseline reading. [Reader specification](tla_dictionary_reader_protocol.md)

## Which distance calculations can be skipped?

For $D=0$ a strict improvement is impossible. At $D=1$ only an identical dictionary sequence can improve on FIT. When $D=2$, index each spelling by the original sequence and the sequences obtained by deleting one sign. Any pair within one edit shares at least one of these keys. For insertion or deletion, the shorter form occurs in both sets. For substitution, removing the differing position from both sequences gives an identical key. The exact check on survivors matters. The two sign sequences $ab$ and $ba$ share a deletion key and have edit distance two.

For a larger threshold, let $I(x,y)$ be the sum, across sign types, of the smaller of their counts in $x$ and $y$. The lower bound is

$$
d(x,y) \;\ge\; \max(|x|,|y|)-I(x,y).
$$

An edit alignment of cost $r$ leaves a common ordered subsequence after removing at most $r$ signs from each side. Its length is at most $I(x,y)$, which proves the bound for repeated signs as well as unique ones. The index accumulates the intersection counts from postings and rejects a form only when the bound is at least $D$. This retains short forms with no shared sign whenever substitutions alone can beat the threshold. Each surviving form receives an exact thresholded distance check.

Both filters contain every form closer than FIT. Restricting the minimum to their survivors therefore preserves every qualifying tied address. Taking the union of the raw entries over these addresses preserves the entire witness and label sets. The proofs use mathlib's unit-cost Levenshtein recurrence. The Python index shares the parent reader's integer encodings and returns indices in the parent's original order. [Lean proofs](../formal/ilm_theory/IlmTheory/DictionaryThreshold.lean) · [Callable index](../ilm/tla_dictionary_lookup.py)

## Frozen dictionary and FIT replay

The pooled inventory contains 11,577 native spellings, 12,454 raw lemma IDs and 21,137 edition entries. The registered replay uses 32 original FIT images and 96 modifications of their first addressed word. Two modifications duplicate another requested image, giving 126 distinct PNGs across 128 requests. A further 48 queries use 24 dictionary spellings absent from FIT and one last-sign duplication per spelling. Eight originals have a single ID seen in FIT, eight have a single ID absent from FIT and eight have multiple raw IDs. [Registration](tla_dictionary_lookup_certificate_protocol.md) · [Replay code](../scripts/replay_tla_dictionary_lookup.py)

| Registered queries | Requests | Form distances in the production lookup | Form distances after indexing | Strictly closer | Unanimous raw ID |
|---|---:|---:|---:|---:|---:|
| Original and modified FIT focal words | 128 | 683,043 | 2 | 0 | 0 |
| Dictionary spellings and duplications | 48 | 231,540 | 161 | 44 | 31 |

All 176 decisions matched a separate uncapped edit-distance scan of the entire dictionary. Every returned address reconstructed its native spelling and its original edition witnesses. The 13 closer dictionary probes with conflicting labels retained the baseline. All eight exact queries for a single raw ID unseen in FIT returned that ID. Across the 128 PNGs, the readers returned byte-identical serialized prediction records for all 736 word positions, including all 640 previously known records. The table counts form distances submitted to RapidFuzz. Hash lookups and posting operations also take time. [Per-query receipt and timings](evidence/tla_dictionary_lookup/replay.json)

On one CPU, the median warm time for a complete 128-PNG pass was **0.617 s indexed and 0.768 s exhaustive**, a 19.7% reduction. The indexed reader finished sooner in all six paired passes with alternating order. Building the additional index took 0.068 s. The entire verification and timing process took 15.80 s and peaked at 453 MiB resident. Both methods ran the original nearest-FIT reader on every picture. The timed cohort produced zero dictionary replacements, so these times describe this mix of spelling distances and abstentions.

Two additional targeted cases exercise ties across distinct dictionary forms, a branch absent from the registered 176 queries. Removing sign 0 from form 111 yields three forms at distance one, against a FIT minimum of two. Five edition entries carry three raw IDs, so the reader retains the baseline. Removing sign 7 from form 165 yields forms 165 and 166 at distance one, against a FIT minimum of four. Both entries carry raw ID 175260 and the reader returns it. Both full native records matched the production reader. All positions and form indices are zero-based in the frozen inventory. The fixtures also exercise 726 exhaustive small-alphabet comparisons. [Runnable fixtures](../tests/test_tla_dictionary_lookup.py)

Seven new public theorems passed the Lean 4.12 kernel and full axiom audit. The umbrella now contains 1,010 audited results in 75 modules, with 587 proof citations. The separate SpanGrammar audit brings the distinct total to 1,019. The previous audit remains a byte-identical prefix. The combined audits contain only `propext`, `Classical.choice` and `Quot.sound`. [Kernel output](evidence/ilm_theory_axioms.txt) · [Dependency graph](evidence/dynamics/lean_graph.json)
