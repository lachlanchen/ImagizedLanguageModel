# Exact copy-span capacity on verified training revisions

A single edit can express 187 of the 197 changed human targets (94.9%). A second edit raises the ceiling to 194 (98.5%). The remaining three each require three edits. Every target word image occurs on its own pictured page. If a writer misses any of the 187 one-edit cases, the required ink and a legal one-edit placement were both available. This census measures what the action space can express when given the target. A predictor must still infer the intended change from the source. [Registration, 99c98f10](standalone_copy_span_ceiling_protocol.md) · [Counts](evidence/standalone_copy_span_ceiling/result.json)

| Accepted training targets | Inputs | Exact with ≤0 edits | Exact with ≤1 | Exact with ≤2 | Every target word present | Any target word absent |
|---|---:|---:|---:|---:|---:|---:|
| Changed | 197 | 0 | 187 | 194 | 197 | 0 |
| Unchanged | 90 | 90 | 90 | 90 | 90 | 0 |
| All | 287 | 90 | 277 | 284 | 287 | 0 |

The minimum number of nonempty copied spans was one for 188 changes, two for six and three for three. Thus **nine of 197 genuinely require more than one copied span**, even with unrestricted deletions. The tenth change outside one-edit capacity replaces a pronoun with Rakesh Sharma's name and separately deletes “also.” All 5,933 changed-target word positions and all 2,824 unchanged-target word positions had matching page ink. There were zero absent occurrences and zero distinct absent word images. [All edit addresses and replay hashes](evidence/standalone_copy_span_ceiling/witnesses.jsonl.gz)

## First cases in retained training order

| Minimum edits | Training ID (after `decontext/train/`) | Exact witness |
|---|---|---|
| 0 | `-623685470552594909` | The sentence in the Asbestos article already matches the accepted target. |
| 1 | `4264249446358218255` | Insert “St. Louis” from the title before “Rams.” |
| 2 | `3499791492745614670` | Insert “the” before “new” from the selected sentence and “Jacksonville” before “Jaguars” from the title. |
| 3 | `1620255561707873896` | Replace “Both countries” with “Greece and Turkey” from the preceding text. Insert “United States” from the title before “President” and “Truman” from the preceding text after it. |

The two- and three-edit examples also occur first in their respective minimum-copy classes. The case with a separate deletion is `decontext/train/1158614217327188220`. The ledger records zero-based half-open intervals on the original sentence and individual page regions. Both minima have a replayable witness for every input.

## Verification and scope

At each pair of sentence and target cursors, the dynamic program considers retaining an equal word, deleting a nonempty interval, or copying any available target prefix while removing zero or more source words. Every such move advances at least one cursor. The earliest output move in any valid plan belongs to one of these classes, so minimizing over the resulting suffixes covers every plan. Two orderings of the costs give minimum edits and minimum copied spans. An independent forward enumerator constructed all reachable target prefixes on 900 binary fixture cases and four additional cases, including repeated insertions at one boundary and a case where minimizing copies requires extra deletions. Both minima and all three edit ceilings agreed. [Solver](../scripts/measure_standalone_copy_spans.py) · [Exhaustive tests](../tests/test_standalone_copy_spans.py)

A separate verifier read the five regions from each of 287 rendered page rasters, read the target word images from answer rasters and applied the saved source addresses right to left. All 574 plans reproduced the entire target word sequence byte for byte. Six whitespace-delimited tokens in one pair rendered empty across its preceding text, selected sentence and target, and the established renderer omitted them. The census took 7.07 seconds on one CPU with 958,072 KiB peak RSS. The separate raster replay took 6.51 seconds and 966,512 KiB. [Replay verifier](../scripts/verify_standalone_copy_witnesses.py) · [Replay receipt](evidence/standalone_copy_span_ceiling/raster_replay.json)

The verified bank was selected in part because inserted spelling runs had witnesses on the pictured page, and each pair had already received a model review. The total absence of novel target ink is conditional on that selection. The result leaves the frequency of new word images in unrestricted revisions, held performance and the expected gain from any learner unmeasured. [Training selection and review](verified_decontext_training_result.md)
