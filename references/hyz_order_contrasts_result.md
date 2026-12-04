# Can the Huayuanzhuang accounts isolate a change in meaning caused by sign order?

**None of the 4,371 fully checkable account pairs contains the same signs in a different order.** The 95 translated accounts span 52 inscribed pieces. Ninety-four accounts have an edition identity at every sign position, and each of their 94 sign inventories is unique. This remains true when repeated signs count only once. The remaining account, Schwartz 401.12 (OBIMD HD401/11), lacks the tenth of its edition sign IDs. Its 94 comparisons all involve another piece and remain unresolved. [Count receipt](evidence/hyz_order_contrasts/result.json) · [Numbered account alignment](hyz_account_alignment_protocol.md)

| Relation between the two edition sequences | Same piece | Different pieces |
|---|---:|---:|
| Identical complete sequence | 0 | 0 |
| Same sign counts, different order | 0 | 0 |
| Different sign counts | 71 | 4,300 |
| One or more IDs unavailable | 0 | 94 |

The edition does support pairs with different answers. Among fully identified accounts, the counts below use different, independently assigned strict answers to the same question. Polarity, participant and location comparisons also require the same stated predicate. Every pair counted here differs in its sign inventory.

| Changed answer | Same piece | Different pieces |
|---|---:|---:|
| Topic | 26 | 2,216 |
| Polarity | 5 | 17 |
| Actor | 0 | 2 |
| Patient or theme | 3 | 72 |
| Recipient | 0 | 0 |
| Place | 1 | 0 |

The frozen factual reader therefore has **no eligible paired topic accuracy** for a natural change of order alone. For the 94 complete transcripts, including the 75 with a strict topic, no held account’s full edition sequence appeared in the other-piece training roster for its factual fold. This excludes exact complete-transcript repetition among checkable pairs. Shorter formulae, sign identities and topic-associated words can still recur across pieces. The result applies to these 95 aligned accounts. [Factual fold rosters](evidence/hyz_pictured_facts/freeze.json) · [Edition-derived questions](schwartz_proposition_result.md)

This post-freeze audit checked 805 original positions. For each account, the publisher’s indexed OBIMD group, its ordered raw sign IDs, the separate project transcription and the frozen feature-ledger digest agreed. Identity here means an assigned non-placeholder edition ID. Sixteen positions carry an ID with a private-use character reading. Restricting the comparison to the 78 complete accounts without such readings also yields zero order-only pairs. Pairwise multiplicity counts and an independent grouping by sorted ID sequence gave the same result. Interpretations come from Adam C. Schwartz’s 2019 edition via the frozen single-reader annotations. [Audit script](../scripts/audit_hyz_order_contrasts.py) · [Schwartz edition](https://doi.org/10.1515/9781501505294) · [OBIMD source](https://huggingface.co/datasets/KLOBIP/OBIMD)
