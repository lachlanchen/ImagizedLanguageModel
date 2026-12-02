# Turning a pictured dictionary fragment into a sentence

Give the reader an aligned headword and dictionary paragraph and the pictured English explanation question. It selects a passage. The writer learns which subject and auxiliary can introduce the opening ink of each clause, and returns the resulting glyphs. A clause that begins with a complete assertion can pass through unchanged. The writer stops at the end of the supplied evidence.

```sh
python3 -m scripts.explain_pictured_origin \
  --writer opening \
  --page models/attested_openings/example/page.png \
  --question models/attested_openings/example/question.png \
  --output /tmp/manitoba-answer.png
```

The example is an English Wiktionary etymology of *Manitoba*. The model supplied “The name is” and preserved the Ojibwe and Cree alternatives, including Canadian syllabic glyphs, and the reference to the Narrows of Lake Manitoba. [Original answer image](example/answer.png)

The 20 kB compressed opening model learns counts from 106 intact dictionary clauses and their corresponding subject or auxiliary omissions. It also uses the separate frozen passage reader in `models/visual_reason_passage/contextual.npz`. Inference uses aligned cells of the depicted typeface and a fixed pictured question. English parsing rules supply weak supervision in training. The fitted tables, character-case correspondences and inference-time punctuation boundaries restrict what the system can write. The writer cannot introduce a missing second piece of evidence by changing a sentence opening. It is available as an explicit alternative in the pictured dictionary interface. [Corpus, assessments and model limits](../../references/attested_openings_result.md)

Example source and derived images © Wiktionary contributors, CC BY-SA 4.0, via Kaikki and Wiktextract. Attribution and release revision are recorded in the [source receipt](../../references/evidence/attested_openings/inputs.json).

For a whole-page example, use the same command with `--evidence whole --page models/attested_openings/example/grishaverse-page.png`. On 24 fresh entries the selected-passage writer gave 16 supported standalone explanations against five for quotation. The whole-page writer gave 15 and produced six complete two-sentence accounts. Five of the six contained new wording. Both modes preserve much of the observed wording verbatim. [Full Grishaverse answer](example/grishaverse-answer.png) · [All four conditions](../../references/evidence/standalone_etymology/result.json)
