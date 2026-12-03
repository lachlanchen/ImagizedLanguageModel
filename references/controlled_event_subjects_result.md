# Enhanced nominal subjects on the frozen event-argument pages

Of 14,576 training predicates whose nominal subject was absent under the primary rule, 3,498 (24.0%) had one compatible subject head in the enhanced dependencies. The corresponding held count was 686 of 2,730 (25.1%). Both counts exceed the registered minima of 500 training predicates and 50 held predicates for comparing the two sources of supervision. Both primary readers were trained with the original labels. [Audit protocol](controlled_event_subjects_protocol.md) · [Primary preparation](evidence/optical_event_arguments/preparation.json)

| Treebank and split | Accepted predicates | Primary subject absent | Unique enhanced head | Active actor | Passive undergoer |
|---|---:|---:|---:|---:|---:|
| EWT train | 21,291 | 8,188 | 2,099 | 2,077 | 22 |
| GUM train | 16,471 | 6,388 | 1,399 | 1,343 | 56 |
| EWT development | 2,604 | 1,059 | 258 | 253 | 5 |
| GUM development | 2,580 | 967 | 261 | 252 | 9 |
| PUD test | 2,109 | 704 | 167 | 167 | 0 |

The primary extraction uses basic dependencies and can inherit a subject through coordination. For a missing active actor or passive undergoer, we inspected the DEPS field of every integer-indexed surface word on its page. The dependent had to differ from the marked predicate, point to that exact predicate with an `nsubj` relation, and agree with its registered voice. Multiple relations on the same word count as one head. Of the 3,498 admitted training heads, 3,216 bore `nsubj:xsubj`, 204 bore `nsubj`, 55 bore `nsubj:pass:xsubj`, and 23 bore `nsubj:pass`. The predicate itself was an `xcomp` in 3,061 cases and a `conj` in 408. The receipt cross-tabulates exact enhanced relations by the predicate's basic incoming relation for each file. [Corpus counts and independent recount](evidence/controlled_event_subjects/coverage.json)

| Outcome on a primary absence | Training | Held |
|---|---:|---:|
| Unique compatible head | 3,498 | 686 |
| No enhanced nominal-subject edge | 10,747 | 1,998 |
| At least one voice conflict | 238 | 35 |
| Multiple distinct heads, all voice-compatible | 93 | 11 |
| Self edge only | 0 | 0 |
| Enhanced annotation unavailable | 0 | 0 |

Every integer word on the audited missing-subject pages had a DEPS entry. There were zero self edges. Counting multiple heads independently of voice gives 106 training and 14 held cases, including 13 training and three held predicates already counted under voice conflict. These are disagreements between two annotation rules. Enhanced edges can result from automatic conversion or propagation. A unique edge establishes an annotated grammatical head. Its presence alone cannot establish an author's intended referent.

## What the frozen readers returned

The joined comparison verified the predicate ID, word count, voice, inheritance flag and both primary role labels for all 7,293 held events in each ledger. Each row below uses the same predicates in both arms. Only the role with the disputed absence enters the count. “Other” denotes a different overt word position. [Joined counts, paired tables and ledger hashes](evidence/controlled_event_subjects/held_readers.json)

| Held split | Conflicts | Optical absence | Optical enhanced | Optical other | Geometry absence | Geometry enhanced | Geometry other |
|---|---:|---:|---:|---:|---:|---:|---:|
| EWT development | 258 | 237 | 15 | 6 | 245 | 5 | 8 |
| GUM development | 261 | 246 | 10 | 5 | 257 | 1 | 3 |
| PUD test | 167 | 160 | 4 | 3 | 167 | 0 | 0 |
| **All held** | **686** | **643** | **29** | **14** | **669** | **6** | **11** |

Both readers returned absence on 627 conflicts and the enhanced head on one. All 29 optical and six geometric enhanced-head matches were active subjects. Of the 14 passive conflicts, the optical reader returned absence on 11 and another overt position on three. Geometry returned absence on all 14. These are secondary position counts conditional on annotation disagreement. The primary scores retain their original credit. The audit establishes coverage for a subsequent supervision comparison. The effect of training with enhanced heads remains unmeasured.

## Using the training overlay

The gzip JSON Lines file contains one record per admitted training predicate in primary sample order. It contains addresses, hashes, indices and dependency labels. Sentence text, word forms, images and held labels are excluded. The SHA-256 of the compressed overlay is `d4a667b6ea3ed172778e40bf7acd36c1e3b051a82e0150525331edf88c5ff1ca`. [Training overlay](evidence/controlled_event_subjects/training_heads.jsonl.gz) · [Authenticated loader and audit](../scripts/etym/audit_controlled_subjects.py)

Join `case_id` to the first element returned by `samples("train")`. Both `predicate_index` and `head_index` index the raster word tuple from zero, including punctuation. The primary absence index is the page's word count. The corresponding raw integer CoNLL-U IDs, `predicate_id` and `head_id`, start at one.

```python
from scripts.etym.audit_controlled_subjects import training_heads
from scripts.etym.prepare_event_arguments import samples

overlay = {row["case_id"]: row for row in training_heads()}
for case_id, words, predicate, actor, undergoer, passive, inherited in samples("train"):
    if case_id in overlay:
        row = overlay[case_id]
        assert predicate == row["predicate_index"]
        assert (undergoer if passive else actor) == row["words"] == len(words)
        head_ink = words[row["head_index"]]
```

The source key identifies the treebank, split and sentence. In the pinned file named by `file`, read `length` bytes starting at `offset` and compare the SHA-256 with `block_sha256`. The word at `head_id` carries the edge to `predicate_id`. The field `enhanced_relations` records its exact spelling. The independent recount rebuilt the primary roles from these raw blocks, scanned each missing subject's raw DEPS entries by literal governor ID, and matched every serialized training record and the digest of all admitted held records. The census and ledger join ran sequentially on one CPU core in 2.52 seconds combined, with a peak RSS of 396 MiB and a 2 GiB address-space limit. [Primary source locators](evidence/optical_event_arguments/source_locators.jsonl.gz) · [Verification tests](../tests/test_controlled_event_subjects.py)
