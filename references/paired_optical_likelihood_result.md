# A correct preference can disappear during free visual writing

The two trained writers each received the same 26 dictionary pages and 26 mechanical word exchanges. Twenty of the 46 reviewed pages lacked a pair of disjoint eligible word witnesses. We compared four complete pictured-answer likelihoods per writer and family. The original word and its replacement occurred on both versions of the source. Correctly choosing a familiar answer on the unchanged page alone could therefore give a misleading impression of binding. [Registration](paired_optical_likelihood_protocol.md) · [All probabilities and decisions](evidence/paired_word_binding/result.json) · [Original pages, targets and emitted PNGs](evidence/paired_word_binding/outputs.zip)

| Measurement | Ordinary writer | Evidence-supervised writer |
|---|---:|---:|
| Preferred the corresponding answer on both sources | 15/26 | 17/26 |
| Paired cost below half a bit per page | 15/26 | 17/26 |
| Mean paired cost, bits per page | 3.986 | 2.120 |
| Mean cost with the first page repeated, bits per page | 14.111 | 13.075 |
| Wrote two nonempty groups and stopped | 16/52 | 13/52 |
| Bound both words to the corresponding groups on both pages during free generation | 0/26 | 0/26 |
| Wrote both complete targets exactly | 0/26 | 0/26 |

A distribution that gives equal probabilities to the two supplied answers costs one bit per page. A strongly biased distribution that ignores the exchange can cost considerably more. Both writers preferred the matching version on a majority of pairs. Several confident wrong choices brought the *mean* cost above one bit. For free writing the registered statistic requires the words in the correct clauses and termination. The result does not identify how many surrounding words a human reader might find useful.

The first eligible entry is *duodenum*. Its original explanation concerns a Medieval Latin name and the organ's length. The ordinary writer repeated “to the ending” in its free answer. The evidence-supervised writer repeated “Medieval” and “to its length”. Exchanging an adjective and a noun with punctuation also produced an unnatural target. This illustrates a limitation of mechanical exchanges. Original and edited sources come from the writers' training families. The experiment measures conditional preference, role retention and stopping on those familiar families. Generalization requires separate sources and independent free-answer review. The counts support training on source changes while retaining free generation as a primary check. [First source and raw responses in the archive](evidence/paired_word_binding/outputs.zip) · [Four-way computation](../scripts/measure_paired_word_binding.py)
