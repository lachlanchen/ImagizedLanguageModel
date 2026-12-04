# Dictionary recall when the usage itself is a training headword

**Neither writer reproduced a complete TRAIN gloss for any of the 75 compounds when given the compound in the same format used for dictionary training.** Their previously frozen answers to the original headword and usage also scored 0/75 against these compounds’ glosses. The broad fit had seen dictionary pairs for all 75 compounds. The repeated fit had seen dictionary pairs for the 14 original heads. Both scored 0/14 on that shared subset. [Registered diagnostic](visual_dictionary_head_query_protocol.md) · [Counts and paired transitions](evidence/visual_dictionary_head_query/result.json)

The cohort includes every complete usage strip among the 408 development queries that was physically identical to a headword in the expanded TRAIN dictionary. The 75 eligible usages represented 75 distinct pictured headwords. For the new query, the writer saw the DEFINE event, the complete compound and a separator followed by zero usage cells. A hit required an exact match to any complete pictured TRAIN gloss for that headword and an emitted EOS. Each of the 150 new answers was generated once on CPU with the original checkpoint and decoder. [Case ledger with TRAIN gloss addresses](evidence/visual_dictionary_head_query/rows.json) · [All original PNGs](evidence/visual_dictionary_head_query/pixels.zip)

| Dictionary head source | Usages | Broad EOS, original → dictionary query | Repeated EOS, original → dictionary query |
|---|---:|---:|---:|
| Original TRAIN bank | 14 | 14 → 12 | 13 → 9 |
| Supplement only | 61 | 60 → 51 | 53 → 37 |
| All | 75 | 74 → 63 | 66 → 46 |

The remaining answers ran to the 192-event cap. Both query formats missed every reference, giving zero paired gains and losses within each arm and zero paired differences between arms. The dictionary query increased the cap count from 1 to 12 for the broad fit and from 9 to 29 for the repeated fit. [Models and training exposures](../models/visual_dictionary_writer/README.md)

The first eligible usage was 老兵. Its sole attached TRAIN gloss reads “veteran; old soldier”. Given 老兵 as the entire dictionary head, the broad writer ended with “to be and a state” and the repeated writer ended with “stand (a stand of a stater)”. Their original usage-conditioned answers were “to start a state” and “to be and a surn of a surname”, respectively. Both first-miss folders preserve the native head, usage, four answers and TRAIN gloss. [First-miss specimens](evidence/visual_dictionary_head_query/specimens.zip)

This measures exact recall of a compound’s dictionary wording. A gloss for the entire compound can express a different meaning from the requested sense of a word inside it. The diagnostic used TRAIN definitions exclusively and collected no semantic judgments. To repeat the source join and pixel recount without rerunning inference, use `python -m scripts.diagnose_visual_dictionary_head_query --verify`. [Recount implementation](../scripts/diagnose_visual_dictionary_head_query.py)
