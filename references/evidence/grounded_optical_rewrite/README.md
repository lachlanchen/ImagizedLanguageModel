# Grounded optical rewrite evidence

The editor admitted 45 rules from 16,000 optical alignments across 1,600 independent training sentences. It changed 87 of 400 held encyclopedia sentences (21.75%) and copied 313 unchanged. Six of the 24 sentences selected before inference changed. Those six also appear in the first-24-changed panel. The editor changed one of the 16 passages selected by the contextual dictionary reader across eight development families. Language assessment is pending.

`upstream.json` pins the validation inputs and license. `fit.json` records optical alignment and support counts, archive hashes and the split hash. `result.json` records held-sentence coverage, etymology revision counts, execution bindings and private artifact hashes. [Model and rebuild instructions](../../../models/grounded_optical_rewrite/README.md)

## Masked reading

Open `artifacts/grounded_optical_rewrite/blind.json` in the private workspace. Its top-level arrays are

- `encyclopedia_changed` — the first 24 changed held sentences in frozen group order, or all if fewer changed.
- `encyclopedia_unselected` — the first 24 held sentences in that order, fixed before fitting and retained regardless of change. A case in both panels has the same case and answer IDs.
- `etymology` — both versions of each of eight previously exposed development families. The case path identifies the family and version.

Each object has `case`, `source` and `choices`. Each choice maps an opaque within-case output ID to its exact, whitespace-separated word-image readback. Etymology objects also include `head`, `version` and `question`. Identical PNGs from the two arms within a case share a single choice. Distinct choices appear in lexicographic ID order. The panel includes both the baseline and edited outputs for every displayed case.

## Private image archives

All paths below are relative to `artifacts/grounded_optical_rewrite/`.

- `split.json` records the ordered training and held group digests, zero-based upstream row numbers and the unselected coverage panel.
- `training.zip` contains the original and ten reference PNGs for each training row. `training_pixels.json` maps each member to its SHA-256.
- `votes.json` contains one triple per eligible replacement: the source word-image hashes, replacement word-image hashes and distinct supporting group IDs. `readback.json` gives the recorded spellings for admitted replacement words.
- `emissions.zip` contains every held page, both output PNGs for each held case, all sixteen pictured dictionary pages, the pictured question and both outputs per dictionary page. `pixels.json` maps each PNG member name to the SHA-256 of its stored bytes.
- `ledger.json` associates case IDs, private archive members and arms. It records zero-based substitutions as triples of input start, input length and replacement length. Dictionary entries also record the selector's inclusive word interval. This file reveals the arms.

Readbacks are produced by segmenting the emitted PNGs and matching the resulting ink against the source and training-word spellings. Re-rendering each readback must recover every emitted word image. The dictionary source paragraphs come from Wiktionary contributors via Wiktextract and Kaikki. The edited development pages contain the registered hypothetical changes. [Dictionary attribution](../../../datasets/ilm_etym/origin_reasons/README.md)

The masked assessment is now complete. The pre-assessment run receipt preserves its original status. The subsequent grade file records one model-based reader's decisions and the separate assessment file joins them with the frozen outputs. On the two overlapping encyclopedia panels the counts of faithful, grammatical reformulations were 13/24 changed cases and 3/24 ordinary cases. [Assessment](assessment.json) · [Masked readings](masked_readings.json) · [Interpretation](../../grounded_optical_rewrite_result.md)
