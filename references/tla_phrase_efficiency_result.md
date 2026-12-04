# Native German phrase writing from Egyptian sign images

A CPU writer trained on 12,712 illustrated sentence pairs combined an Egyptian title with a personal name to reproduce a German translation absent from training. Both its contextual and exact-spelling phrase tables recovered this same answer. On 48 separately reserved sources, neither of two masked model readers credited a newly worded contextual answer as a complete translation. [Run the original title example](../models/tla_phrase_writer/examples/title/README.md) · [Complete meaning assessment](tla_phrase_assessment_result.md)

## What the learned writer could express

The writer produced a PNG from each of 522 held sources. It composed 125 replies from learned phrases, including 114 that joined two or more emitting spans. Of those 125 complete replies, 124 had wording absent from training. The other 397 sources lacked a retained phrase path covering the input and received an intact translation from the nearest training source. The trained alignments supply a row and word interval for every phrase. In the exact title example, two distinct training rows supplied the title and the name. [Release and CLI](../models/tla_phrase_writer/README.md) · [Original training addresses](../models/tla_phrase_writer/examples/title/context.json)

| Pictured sources | Development | Test |
|---|---:|---:|
| All sources | 253 | 269 |
| Contextual writer used a phrase path | 63 | 62 |
| At least one edition translation expressible by contextual writer | 3 | 0 |
| At least one edition translation expressible by exact-spelling writer | 3 | 0 |
| Edition translation actually emitted by each writer | 1 | 0 |

The reachability calculation allowed every retained phrase and every legal deletion before beam search. For a source without a complete phrase path it tested the actual intact fallback. The two tables could spell a reference on two common development sources and one additional source apiece. All three attainable contextual wordings could be written by joining multiple emitting spans. A second word-level calculation agreed in 1,569 comparisons across 523 source–translation alternatives. All eight representative derivations reconstructed the authentic target PNG from their training addresses. None of the 48 panel sources had an expressible edition wording. A different German wording could still earn whole credit, as the TEST title of the royal scribe Kai did. Widening the search beam alone leaves this wording bound in place. [Complete census and per-source ledger](evidence/tla_phrase_held_capacity/result.json) · [Decision procedure](tla_phrase_capacity.md) · [Original assessment images](evidence/tla_phrase_assessment/specimens.zip)

## Cost at the observed quality

Each comparison used the identical source strip. The native endpoint included image reading, phrase lookup, decoding, possible retrieval and production of the full German PNG in one CPU process. The relay ran the optical reader on CPU and sent its German glossary to local Qwen3-VL 8B. The relay time includes the reader projection and local HTTP request. It includes the initial model load on the first request. Both endpoints ran serially. [Registered comparison](tla_phrase_release_protocol.md) · [Timed requests](evidence/tla_phrase_accounting/rows.jsonl.gz)

| Outcome | Development, 24 sources | Test, 24 sources |
|---|---:|---:|
| Complete native translations, primary / secondary reader | 0 / 0 | 1 / 2 |
| Complete glossary-relay translations, primary / secondary reader | 0 / 0 | 0 / 0 |
| Native request time, seconds summed | 0.0902 | 0.0688 |
| Relay projection and HTTP time, seconds summed | 11.0981 | 7.7624 |
| Ratio of summed request times | 123.1 | 112.8 |
| One-sided paired probability for native superiority, primary reader | 1.0 | 0.5 |

Across the 48 requests the native writer took 0.1590 seconds and the relay 18.8605 seconds, a 118.7-fold latency difference. Removing the first request from both endpoints gives 0.1568 versus 14.9239 seconds over the remaining 47, a 95.2-fold difference. A fresh contextual CPU deployment took 1.50 seconds to load and required 13,031,495 bytes of project files plus the Python runtime and libraries. The relay's optical reader took 0.63 seconds to load separately, and the large model occupied 10,210,393,456 GPU bytes. The native fit used 31.9 CPU seconds including the service's verification. Training the pretrained relay model was outside the experiment. FLOPs and energy remain unmeasured. Neither split met the registered requirement for superior whole-translation quality. [Paired results](evidence/tla_phrase_accounting/result.json) · [Deployment recount](evidence/tla_phrase_cli_replay/replay.json) · [Relay resource measurements](evidence/tla_phrase_relay/cost.json)

The 48 lines came from distinct, prospectively selected release components. The corpus contains standardized printed signs and lacks original-document identifiers. Two model readers compared anonymized outputs to the scholarly translation and disclosed prior TLA work and limited Egyptological expertise. Both accepted the intact fallback describing Kai as royal records scribe. On a development imperative both rejected the new phrase answer *Wende bin* and accepted the retrieved *Wende dich um/ab!*. On test the two readers differed on an impersonal rendering of a passive imperative. The contextual and exact-spelling writers received the same whole credits from each reader. The next data qualification follows physical objects across the two TLA editions before reserving a further independent comparison. [Assessment and original answers](tla_phrase_assessment_result.md) · [Object-level qualification](tla_document_partition_protocol.md)
