# Reading one Egyptian spelling in two sentences

The highlighted word in these two lines has identical pixels. In Earlier Egyptian row 427 the edition reads it as the suffix pronoun *=sn* (lemma 10100). In row 12228 it gives the enclitic pronoun *sn* (lemma 136190). The contextual reader selected both. These were the first two occurrences paired in source order for which it recovered both distinct edition readings. Open the HTML files locally to inspect the complete lines, their original word images and the competing readings. [Suffix pronoun in row 427](first.html#word-15) · [Enclitic pronoun in row 12228](second.html#word-2)

Context also introduced errors. In row 1246, the spelling *sꜣ* has edition lemma 125670, whose German entry includes “Rücken” (back). The spelling-only reader selected that ID. The contextual reader chose 125680, whose entry includes “Außen” (outside). Both entries list multiple wordings. This was the first contextual loss against the spelling-only reader in the separate transition ledger. [Read the line and inspect the alternatives](loss.html#word-14)

To reproduce the first page from the repository root, run

```sh
python -m scripts.explain_tla_reading --source models/tla_contextual_reader/examples/context/first.png --output /tmp/egyptian-reading.html
```

The three pages reproduce byte for byte from fresh CLI processes. All 51 displayed word crops match the corresponding pixels in the frozen archive. The percentages give the reader's probabilities among attested training lemmas for each spelling. The German text comes from the selected dictionary entry. The Egyptian editions and dictionary records are credited to the Thesaurus Linguae Aegyptiae and the contributing academies under CC BY-SA 4.0. [Replay and source hashes](replay.json) · [Selection and full results](../../../../references/tla_word_reading_assessment_result.md) · [Edition and licence details](../../../../references/tla_lexical_supervision_result.md)
