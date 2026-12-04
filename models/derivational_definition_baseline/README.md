# Write an English derivational definition

This CPU writer takes one PNG with four rows showing the derivative, base, position-marked affix and first attested base definition, in that order. Its transfer mode chooses among programs learned from complete WordNet definitions. Its nearest mode returns the intact first definition from the closest FIT donor. Each CLI invocation writes the actual definition as a native PNG.

Run either mode from the repository root.

```bash
python -m scripts.write_derivational_definition source.png \
  --mode transfer --output definition.png --trace definition.json
python -m scripts.write_derivational_definition source.png \
  --mode nearest --output nearest.png --trace nearest.json
```

Use `ilm.derivative_ink.source(head, base, affix, base_gloss)` to construct a canonical input. `ilm.derivative_ink.read_answer(png_bytes)` reads the emitted surface. Printable ASCII occupies fixed 16 × 24 grayscale cells. The common codec collapses repeated whitespace. The primary face is DejaVu Sans Mono. The lexical fields, affix analysis, font, segmentation and base meaning are supplied. An incorrect base sense can therefore affect both predictions.

The Python API is `ilm.derivational_definition_baseline.Baseline.load()`. A restored instance supports `predict(png_bytes, mode)` and `predict_all(png_bytes)`. The result contains the native PNG bytes, number of printed character cells, stop, FIT-surface membership and training row ID. In the trace, `training_sense_index` is zero-based. A nonliteral program records half-open donor-target and new-answer spans and the source-field cells that supply the copied or inflected text. An intact retrieval has a donor address and no program spans. The writer exhausts one complete program or donor at EOS. An unavailable answer has an explicit empty stop.

Retrieve within the pictured affix when possible. The similarity combines words and adjacent word pairs in the base definition, its character trigrams, and character bigrams of the base and headword. Programs preserve literal donor wording and can replace whole headwords, bases, regular inflections and contiguous base-gloss spans. The family-excluded selection queries choose among intact retrieval, the donor's most supported applicable program, a family-frequency vote and a vote from the 32 closest rows. The IDF statistics see unlabeled FIT source text from all families. Scores on the rows used for this choice measure calibration.

The source relations are credited to English Wiktionary contributors via Kaikki/Wiktextract (CC BY-SA 4.0). Definitions come from Princeton WordNet 3.0. The source release found no eligible LocalKnowledgeTerminal-only morphological triples. [Source protocol](../../references/affix_definition_data_protocol.md) · [WordNet licence](WORDNET-LICENSE.txt)

## Fitted state and CPU cost

The fit read back 7,754 pictured inputs across 4,488 families and 13,019 addressed sense images. They supplied 11,597 distinct definition strings and 11,347 programs. At least one program used a source field on 3,748 FIT rows. The global policy selected on 512 family-excluded queries was `common`. 13 affixes had enough validation families for a separate choice. [Validation scores](../../references/evidence/derivational_definition_baseline/validation.json.gz)

The fitted model file occupies 1,375,893 bytes. On one pinned CPU, fitting and the built-in checks took 20.68 seconds before the final receipt write. The service used 242.5 MiB peak cgroup memory. [Fit receipt](fit.json) · [Service exit and execution order](../../references/evidence/derivational_definition_baseline/fit_order.json)

| Mode | Fresh CLI, seconds | Warm median, milliseconds |
|---|---:|---:|
| transfer | 0.659 | 3.07 |
| nearest | 0.636 | 3.68 |

Each fresh CLI read the first FIT page and wrote the answer PNG and trace. Warm times cover the first 32 FIT pages per mode. The typed and PNG interface can normalize exact known-font pages. [Product CLI](../../docs/define-derivative.md) · [Native replay](../../references/evidence/derivational_definition_baseline/replay.json)
