# Optical coverage of Wikipedia sentence splits

The visual writer’s source and bank words, extended by a single edit to a copied source word, could express both reference sentences and retain the registered markers on **94,972 of 100,000 Wikipedia training pairs**. The threshold was 50,000. Even copying whole source words alone cleared it, at 58,927 pairs. Stage 0 supports proceeding to the separately measured million-pair comparison. The next decision depends on whether the writer assigns the right participant and qualifier to each clause. [Registration](discofuse_optical_training_protocol.md) · [Binding proposal, section 4](../claude-codex-link/who-did-what-and-how-surely.md) · [Full counts and provenance](evidence/discofuse_optical_training/result.json)

## What the word operations covered

The sample contains 2,829,413 target words across 200,000 sentences. Each pair required exact optical coverage of every word in both sentences. The last column also requires each source marker to appear at least as many times in the targets. Every selected source and target rendered successfully.

| Available operations | Both sentences reachable | Missed target words | Pairs admitted |
|---|---:|---:|---:|
| Copy a source word | 58,927 | 47,631 | 58,927 |
| Also emit a frozen bank word | 73,610 | 29,893 | 73,609 |
| Also edit one source word | 94,974 | 5,492 | **94,972** |
| Sensitivity check allowing the same edits to bank words | 95,384 | 5,075 | 95,382 |

Initial ASCII case exchange accounted for **24,366 of the 24,401** newly covered word occurrences in the registered edit comparison. The other 35 comprised 16 additions of *s*, 12 of *ed*, one of *es*, three removals of *s* and three insertions of leading punctuation. Counts credit an exact source or bank word first. Punctuation separated by whitespace in the release is a word of its own. The editor could perform one operation per source word and had to retain a lexical stem. Every inserted 32×32 glyph came from an address in the current source or the 3,428-word atlas. [Audit implementation](../scripts/etym/audit_discourse_coverage.py) · [Grounded writer repertoire](grounded_ink_writer_protocol.md)

## Coverage by construction

| Published discourse type | Pairs examined | Pairs admitted | Missed target words |
|---|---:|---:|---:|
| SINGLE_APPOSITION | 5,148 | 4,944 | 205 |
| SINGLE_CATAPHORA | 2,103 | 705 | 1,413 |
| SINGLE_CONN_INNER | 7,279 | 7,204 | 75 |
| SINGLE_CONN_INNER_ANAPHORA | 2,732 | 2,186 | 624 |
| SINGLE_CONN_START | 1,689 | 1,673 | 16 |
| SINGLE_RELATIVE | 3,154 | 3,000 | 156 |
| SINGLE_S_COORD | 25,807 | 25,593 | 214 |
| SINGLE_S_COORD_ANAPHORA | 8,769 | 6,631 | 2,506 |
| SINGLE_VP_COORD | 43,319 | 43,036 | 283 |

| Published coreference replacement flags | Pairs examined | Pairs admitted | Missed target words |
|---|---:|---:|---:|
| Neither | 88,329 | 86,009 | 2,338 |
| Pronoun only | 10,351 | 7,753 | 3,021 |
| Nominal only | 786 | 782 | 4 |
| Both | 534 | 428 | 129 |

Cataphora had the lowest admission rate at 33.5%. Verb-phrase coordination accounted for 43,319 rows and admitted 99.3%. Selecting only passing rows therefore changes the mix of constructions used for fitting. The per-type and joint-flag denominators should accompany the successor binding comparison. [Counts and rates at every coverage level](evidence/discofuse_optical_training/result.json)

A registered marker appeared on 2,953 source pages. Two lost all markers. One more lost one occurrence of a repeated marker. All three decreases involved *may*, and two affected otherwise reachable pairs. This case-insensitive surface check includes *May* and cannot distinguish the month from the modal verb. A retained marker can still qualify the wrong fact.

## Sampling and interpretation

The original unbalanced Wikipedia training TSV supplied the first 100,000 eligible rows in file order. Of 186,288 rows scanned, 86,288 lacked the required SINGLE_ prefix. There were no other skips, unexpected columns or field-count mismatches in that prefix. The training header contained exactly the eight documented columns. Only the unbalanced training member was opened. The frozen roster preserves the published whitespace, both target sentences and raw row locators. Archive generation `1623877415596491` matched the published object MD5 `05434808a0dd6780685a2b3a5abea672`. [DiscoFuse release and CC BY-SA 3.0 attribution](https://github.com/google-research-datasets/discofuse) · [Geva, Malmi, Szpektor and Berant, 2019](https://aclanthology.org/N19-1348/)

| Bound input | SHA-256 |
|---|---|
| Wikipedia ZIP | `e8a5ec52cdd9820ce9b410b47c3a57a49a300470c976202cd7caab613658ebfe` |
| Full uncompressed training TSV | `d398548d3d5559c7b6522bcea6c10b3f0e7f8a4569096a07be48d4c21e489d11` |
| Ordered roster, original header and selected lines | `82ec3ba85e06a243af539100e9bfac5e703148bc0f285f2e876823cc17c8ae2a` |
| Optical word atlas | `13e1dcb9c5134df6156546d00d90f8eee9e94b1bfb42b995315ad6ed3f8c6d60` |

The audit took 46.6 seconds on one low-priority CPU core, including hashing and roster preparation. An independent replay read all 100,000 raw row locations, reconstructed each supported word from its saved bitmap addresses, and reproduced the coverage and marker totals in every stratum. Reference targets supplied the requested words for this replay. The current recurrent prose writer has no learned anchored-edit action. Learning to choose those operations, generating two grammatical sentences without a reference, and preserving the meaning of both members of a binding edit remain separate tests. The million-pair proposal sets a held binding target below 0.5 bit per page for the arm trained with paired edits. [Stage criteria](../claude-codex-link/who-did-what-and-how-surely.md#4-a-proposal-for-the-long-fit)
