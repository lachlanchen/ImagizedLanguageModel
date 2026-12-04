# When copying a pictured word makes a definition writable

Allowing a writer to copy words from its pictured input made at least one complete dictionary sense writable for **736 additional derivatives in 663 lexical families**. The calculation used all 7,754 training requests. For each request, the output vocabulary excluded every definition in the same connected head–base family. The source supplied the head, base, affix and a definition of the base. Two independent word counts agreed on all 106,517 target word occurrences. [Protocol](derivative_family_support_protocol.md) · [Source release and attribution](affix_definition_data_result.md) · [Counts and addressed example](evidence/derivative_family_support/result.json)

| Training-family analysis | Other families' output words | With pictured words |
|---|---:|---:|
| Target word occurrences available, of 106,517 | 96,984 | 98,262 |
| Complete sense wordings attainable, of 13,019 | 6,869 | 7,756 |
| Requests with any attainable sense, of 7,754 | 4,664 | 5,400 |
| Minimum word edits summed over all senses | 9,543 | 8,265 |

The first newly reachable request in release order is **adverbial**, with the supplied base **adverb** and suffix **-ial**. The base definition is “the word class that qualifies verbs or clauses.” WordNet's first noun sense for the derivative uses *adverb*. The other training families supply every other word in that sense. Copying the base from the image supplies the missing word. The published image reproduces the original input hash. English Wiktionary contributors supplied the morphological analysis through Kaikki. The definition comes from Princeton WordNet 3.0, noun synset 06324355. [Original input](evidence/derivative_family_support/source.png) · [WordNet licence](evidence/affix_definition_data/WORDNET-LICENSE.txt)

For a definition of length (n), with (m) word occurrences available to the writer, the minimum word edits to a stopped sequence are (n-\min(m,47)). One sense exceeds the 47-word limit. Even with copying, 2,354 requests have no fully attainable dictionary wording under family exclusion. The counts give the writer its best possible choices at every position. Selecting an apt sense, putting the words in order, stopping and producing a valid paraphrase require a generation assessment. [Proof and assumptions](definition_surface_pool_certificate.md) · [Per-request ledger](evidence/derivative_family_support/rows.jsonl.gz)
