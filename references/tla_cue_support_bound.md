# How many Egyptian translations can change when dictionary wording changes?

The two reader modes supply different visible German cues on 391 of 730 new Egyptian sources. Given a fixed deterministic writer and a consistent whole-meaning judgment, at most those 391 sources can gain or lose whole credit. Both registered panels select exclusively among changed inputs, one per component. Their support for a change is consequently much higher than in the full cohort. [Study protocol](tla_lexical_cue_translation_protocol.md) · [Independent aggregate counts](evidence/tla_cue_support/bounds.json)

| Source-only count | Development | Test | Combined |
| --- | ---: | ---: | ---: |
| New distinct source images | 359 | 371 | 730 |
| Identical serialized cues | 168 | 171 | 339 |
| Different serialized cues | 191 | 200 | 391 |
| Maximum absolute whole-credit difference, percentage points | 53.20 | 53.91 | 53.56 |
| Original components with at least one possible change | 63/64 | 60/64 | 123/128 |
| Mean within-component ceiling, percentage points | 53.73 | 52.79 | 53.26 |
| Selected sources with different cues | 16/16 | 16/16 | 32/32 |

Component coverage includes all original components. One development component contributed no new eligible line. The mean within-component ceiling weights each of the 63 nonempty development or 64 nonempty test components equally. Each component's value is its count of differing inputs divided by its number of new sources. A component with one differing input can have a small within-component ceiling even though it counts toward component coverage.

## The bound

For source \(i\), let \(x_i\) be the same original PNG in both calls, and \(a_i,b_i\) the exact UTF-8 serializations of the two ordered cue lists. Fix the writer, prompt template, decoding and tie rule. Include the termination or failure status in its output if the acceptance rule uses it. Let \(A_i\) give either zero or one whole-meaning credit to that output on that source, using a common judgment across calls. If \(a_i=b_i\), both calls supply the same input to the same function, so their outputs and credits coincide. On every other row the signed credit difference lies in \([-1,1]\). Thus for any subset \(S\) and nonnegative weights \(w_i\),

\[
\left|\sum_{i\in S} w_i (A_i(F(x_i,a_i))-A_i(F(x_i,b_i)))\right|
\leq \sum_{i\in S} w_i\,\mathbf 1[a_i\ne b_i].
\]

The same right-hand side bounds the total weight of gains **plus** losses. No positive minimum follows since a writer may ignore the cues. With distinct sources, a possible deterministic writer and binary grading rule can realize either extreme by assigning two differently credited outputs on every changed pair. Tokenizer collisions, clipping, identical decisions on different inputs and multiple acceptable translations can lower the bound for a particular engine or passage. The function argument needs a shared tie rule, including at exact score ties.

If inference or review has independent randomness on repeated identical inputs, two realized votes can differ there. With identical conditional output and grading laws on matched inputs, their *expected signed* difference is still zero. This gives the same bound on the expected signed gain, while independently sampled raw disagreements may exceed it. For instance, two independent fair binary votes disagree with probability one half. Replaying identical random choices restores the deterministic argument when execution is reproducible under that coupling.

## Conditioning and selection

Among sources with any change of predicted lemma ID, actual serialized wording differs on 191/201 development and 200/217 test lines. Ten and seventeen lines respectively change an ID while showing exactly the same cues. Across word positions, 313/2,193 and 364/2,413 change lemma ID, while 279 and 320 change visible wording. Of the wording changes, 86 and 115 supply wording on just one side.

Conditional on different serialized cues, the possible whole-credit gain ranges from zero to one per source, as does the possible loss. Conditional on identical cues, both are zero. On the 16 selected sources in either split the signed net may therefore range from −16 to +16. Even a measured panel net \(g\) would only constrain the full development count to \([g-175,g+175]\), or the full test count to \([g-184,g+184]\), without further assumptions about the unresolved changed pairs. These are logical ranges. No held translations or outcome judgments enter them.

## Verification

The recount authenticated the external census and source-preparation hashes, both compressed cue ledgers, both source rosters and both PNG archives. For every source it reconstructed native tile hashes, word positions and intervals from the original PNG. It rebuilt the two canonical cue lists from the per-word lexical records and compared their UTF-8 bytes directly. It also recomputed the registered component and source selection on the complete enrollment. The receipt commits to both selected ID orders without listing any specimen. This checks the visible input contract; actual execution and grading require separate evidence.

The optional per-source ledger records the two input digests alongside each source PNG digest. Each input digest binds a fixed domain separator, the 32-byte PNG digest, an unsigned eight-byte big-endian cue length and the literal UTF-8 bytes. The aggregate receipt includes the SHA-256 of the complete uncompressed ledger. Reproduce it with the following command. [Recount program](../scripts/audit_tla_cue_support.py) · [Fixtures](../tests/test_tla_cue_support.py)

```sh
python -m scripts.audit_tla_cue_support \
  --census-sha256 44bd006b3e9ea87a321b4c98d0ba53916a37058d311f1faa8ceaa7b0c1f90362 \
  --source-sha256 50abeeb4d3af7043cdb97671475fc079c3ce1ee7df93378505794a31f58abeef \
  --pair-ledger artifacts/tla_cue_support_audit/input_pairs.jsonl.gz
```
