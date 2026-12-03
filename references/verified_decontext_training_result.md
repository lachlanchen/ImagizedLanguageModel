# Individually verified standalone-sentence training bank

Reviewers accepted 197 of 256 human revisions (77.0%) and 90 of 128 unchanged controls (70.3%). The resulting bank contains 287 source–target pairs from 287 distinct training article components. All 384 judgments, including the 97 rejections, remain in the public bank. Each target is the original annotation or, for an unchanged judgment, the verbatim selected sentence. [Registration, f5e5a342](verified_decontext_training_protocol.md) · [Frozen roster, f41a655f](evidence/verified_decontext/roster.jsonl) · [Case-level decisions](evidence/verified_decontext/bank.jsonl) · [Bank receipt](evidence/verified_decontext/receipt.json)

| Review partition | Changed accepted / reviewed | Unchanged accepted / reviewed |
|---|---:|---:|
| A | 63 / 86 | 30 / 42 |
| B | 71 / 85 | 35 / 43 |
| C | 63 / 85 | 25 / 43 |
| Total | 197 / 256 | 90 / 128 |

Selection excluded every component in the earlier training audit and included one candidate per component across the two classes. The registered hash order supplied both requested quotas. Each inserted or replacement run in a changed target has a contiguous word-for-word witness in one of the pictured source fields. A witness shows that the words are available. For example, a rejected revision inserted the title of an article about colonial shipbuilding where the original demonstrative referred to agricultural conditions. Another named a country where the described conflict concerned a smaller region. Several unchanged controls retained a fee, time or place that a reader could identify only in the paragraph.

Each partition had a different model reviewer. Every case received one judgment on contextual resolution, factual fidelity and grammar. Reviewers saw the original category and selected target, and knew the research purpose. No item received independent human adjudication or a second vote. Selection favors literal source-supported edits and omits deletion-only rewrites. The distinct partitions and their acceptance fractions cannot establish inter-rater agreement. The failed bulk qualification and the subsequent 256-input development evaluation retain their original populations. [Bulk qualification](decontext_source_qualification_result.md)

Import `scripts.etym.prepare_verified_decontext` and iterate `samples('train')` for the accepted pairs in retained release order. The iterator supplies article URL, title, sections, exact paragraph, selected sentence, Unicode span, one original annotation and one target string. Every yielded source and target matched its public SHA-256 in a full replay. The bank SHA-256 is `c3e36d46e05577b86162125d81ab2bea6f4dd9d972150a98d15f01a85eee0dd0`. The public roster binds each word-run witness and the underlying training manifest provides raw release locators. Run `python -m scripts.etym.prepare_verified_decontext select` to replay selection and `python -m scripts.etym.prepare_verified_decontext seal` to reproduce the bank from the three committed reviews. [Builder and training API](../scripts/etym/prepare_verified_decontext.py)
