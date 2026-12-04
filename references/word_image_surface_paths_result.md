# Where the word-image writer loses an exact translation

The English renderer could draw at least one credited translation for 92 of 128 new Mandarin sentences using its largest canvas. The genuine writer’s predicted canvas left enough slots for 39. After its first confidence-ranked commitments, only 13 could still reach a credited wording. One survived the second pass and none survived the third. The fourth pass therefore began with every exact reference already excluded. [Prospective protocol](word_image_surface_paths_protocol.md) · [Frozen word choices](evidence/visual_word_translation/freeze.json) · [Per-source and per-reference counts](evidence/word_image_surface_paths/rows.jsonl.gz)

| Sources with a complete wording still possible, out of 128 | Genuine, four passes | Permuted spelling features, four passes | Genuine, one pass |
|---|---:|---:|---:|
| Largest canvas of 37 slots | 92 | 92 | 92 |
| Model’s predicted number of slots | 39 | 47 | 39 |
| After pass 1 | 13 | 14 | 0 |
| After pass 2 | 1 | 1 | — |
| After pass 3 | 0 | 0 | — |
| After pass 4 | 0 | 0 | — |

The counts include any path that draws the original glyph cells, places the original spaces and emits the end marker within the 192-cell limit. A slot may draw zero spaces before its word. Adjacent slots can therefore spell a word missing from the 25,871-entry inventory. At maximum width, 104 of the 147 credited English alternatives were drawable. Of these, 32 contained at least one printed run absent as a complete inventory item. For example, in Tatoeba contributor hamsolo474’s English sentence 8645627 (CC BY 2.0 FR), the separate inventory entries “hero” and “?” can draw the single visible run “hero?”. [English source](https://tatoeba.org/en/sentences/show/8645627) · [Source selection and attribution](evidence/word_translation_sources/preparation.json)

The search retained all reachable positions in the reference image at each slot. It allowed the first end marker to finish the reply even when later slots had assigned words. Each full set of commitments agreed with a direct comparison of the emitted PNG and stop against the reference. A separate calculation worked backwards from possible end positions and reproduced all 147 inventory checks and 1,764 decisions at the predicted widths and subsequent passes. These ceilings concern exact recorded wordings. Other translations can convey the source meaning. [Enumeration](../scripts/trace_word_image_capacity.py) · [Result](evidence/word_image_surface_paths/result.json) · [Lean characterization](../formal/ilm_theory/IlmTheory/MaskedWord.lean)
