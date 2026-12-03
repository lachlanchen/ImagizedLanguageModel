# The English dictionary supplies natural two-sentence targets, but the mined pairs fail qualification

Of 262,744 training passages, 294 distinct headword families had a two-sentence candidate inside a longer page and a natural alternative from another entry. This cleared the registered minimum of 256. **Only 2 of the fixed 32 audited families passed all four quality checks**, against a requirement of 27. The decision is to reject a supervised fit on this rule. The 294 should not be counted as verified naming answers. [Preregistration](dictionary_natural_pair_source_protocol.md) · [Qualification receipt](evidence/dictionary_natural_pair_source/qualification.json)

| Reading check on 32 training families | Passed |
|---|---:|
| Two individually grammatical and informative target sentences | 16 |
| Faithful explanation of the headword’s own name or sense | 17 |
| Both grammatical and faithful | 7 |
| Additional source material to select against | 32 |
| Genuinely related alternative giving an unsupported answer | 17 |
| All four | 2 |

*Foremost* and *grue* passed. The *foremost* entry explains the analogical formation of *former* and the later reinterpretation of *foremost*. A proposed back-formation in a place-name entry provides a different account of the same linguistic process. For *grue*, the pair distinguishes Goodman’s philosophical coinage from Kay’s linguistic use for a colour term encompassing green and blue. A different technical coinage supplies its alternative. Each of these is an extractive example with a visible endpoint after two complete sentences. [All 32 judgments and reasons](evidence/dictionary_natural_pair_source/training_audit.jsonl)

A visible finite verb did not establish a complete sentence. In *Leavittsburg*, the naming information begins with a subjectless “Named for” fragment. In *helium*, the selected text includes an etymology-tree label. In *Mountbatten*, the period after “World War I” caused three actual sentences to be counted as two. Selection also lost qualifications. For *pittakionophobia*, the selected passage reports the coiner’s Greek gloss while omitting the entry’s subsequent correction. Foils could share a word without sharing a topic. *Imaginary* discusses polynomial roots, while its matched river-name entry discusses a linguistic root. [Training locators and exact offsets](evidence/dictionary_natural_pair_source/locators.jsonl)

## Coverage and provenance

The current CC BY-SA 4.0 English Wiktionary shard contains 384,181 records from the local structured Kaikki extraction. Connecting normalized headwords and identical full passages gave 367,358 components. The earlier exposure and dictionary-stream reservations removed 55,832 rows. A further component-level hash reservation removed 65,605. Of 262,744 remaining rows in 252,863 training components, 68,917 met the page-length limit. A total of 662 passed the mechanical window screen and three repeated a family or target. [Source manifest](../datasets/ilm_etym/MANIFEST.json) · [Census and exclusion bindings](evidence/dictionary_natural_pair_source/census.json)

| Deduplicated candidate population | Families | With a matched alternative |
|---|---:|---:|
| Two selected sentences plus another punctuated span of at least four words | 430 | 294 |
| Two selected sentences covering the entire entry | 212 | 154 |
| Leftover text below the additional-sentence criterion | 17 | 12 |

The 294 selective families reuse 199 distinct foil families. The 32 audited families used 30 distinct foils. The earlier 46 editor-written two-sentence targets served only as duplicate exclusions. The reason-span locators, earlier grounded and edited page rosters, and pictured-dictionary reservations also supplied exclusion identities only. A second traversal independently reconstructed the selected components, verified zero protected head or paragraph collisions, and reproduced all 1,318 target offsets. The census took 9.2 seconds on one CPU and peaked at 454.3 MiB RSS. [Fixed audit roster](evidence/dictionary_natural_pair_source/audit_roster.json) · [Verification code](../scripts/etym/verify_dictionary_natural_pairs.py)

The source is English Wiktionary as extracted by Wiktextract and distributed by Kaikki. This shard contains entries retained for structured lexical information. It omits material outside that extraction. The hashes protect known headword and full-paragraph identities. Reworded passages and shared contributors can still cross families. The lexical screen favors explicit naming cues, misses valid unmarked prose and can admit fragments or headings. The organizer, a model reviewer familiar with earlier work, read the actual training paragraphs, selected spans and competing answers with their identities visible. The audit establishes a decision for this extraction rule. It measures neither the prevalence of usable prose across the entire dictionary nor the performance of a trained writer. Private books, held-page versions and WikiSplit revisions furnished no candidate text. [Dataset attribution](../datasets/ilm_etym/README.md) · [Earlier editorial supervision](../datasets/ilm_etym/origin_sentences/README.md)
