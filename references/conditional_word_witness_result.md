# The pictured page changes the preferred word before the writer loses the sentence

On 26 previously seen dictionary entries, the evidence-trained writer changed its choice between two supplied words in the expected direction at 79 of 104 positions when only the pictured source changed. At 37 of those 79 positions, a third output nevertheless had greater probability than the source-supported word on the correct page. The ordinary writer showed the same combination at 32 of its 68 reversals. This explains how a model can respond to a changed source while writing a wrong word. [Registered comparison](conditional_word_witness_protocol.md) · [All event scores and checksums](evidence/conditional_word_witness/result.json)

| At the first occurrence of the decisive word | Ordinary | Evidence-trained |
|---|---:|---:|
| Own word beats the exchanged word, with the correct prefix | 81/104 | 86/104 |
| Exchanging only the source reverses that preference in the expected direction | 68/104 | 79/104 |
| Both clauses on both source versions show the reversal | 12/26 families | 15/26 families |
| A distinct output provably outranks the own word on the correct page | 60/104 | 59/104 |
| Word ranking unresolved under the available bound | 44/104 | 45/104 |
| Original free reply reaches the exact preceding reference words and layout | 2/104 | 2/104 |
| Original free reply then emits the expected word there | 1/104 | 0/104 |

Each family supplies two page versions and two clause positions. For the ordinary writer, 32/52 first-clause and 36/52 second-clause positions reversed. The corresponding counts were 40/52 and 39/52 with evidence supervision. Neither writer freely reached any of the 52 second-clause reference prefixes. Free binding tolerates differences in wording before the decisive words. Under that earlier criterion, both writers failed all 26 complete families. The present prefix count is stricter and cannot judge a paraphrase on its own. These are training families, and exchanging words can yield unnatural English. [Raw free replies and complete supplied-answer comparison](paired_optical_likelihood_result.md)

Each intended and exchanged word received the sum of its source-copy, bank and complete glyph-spelling probabilities. For the remaining lexicon, the summed source and bank probability of one distinct rival is already a lower bound; a break and a stop also compete. A higher measured mass proves the intended word loses. The reverse inference requires the missing spelling mass of all rivals. With both frozen writers, both sources and both targets, all 208 reconstructed complete-answer likelihoods agreed with the earlier scores within 0.000055 nats (predeclared tolerance 0.002). The archived native images and action counts reconciled for all 104 freely written replies. [Replay code](../scripts/measure_conditional_word_witness.py)

The registered majority condition holds for both writers. More than half the required words already lose with the correct preceding words supplied. A training signal that rewards beating a single exchanged answer alone would leave the other competitors unchecked. The million-family comparison already trains the normalized probability of the entire observed word action against the full motor distribution. Judge its terminal weights on held source exchanges, freely written clauses, and dictionary transfer before extending the training budget. [Million-family training](discofuse_paired_writer_protocol.md)
