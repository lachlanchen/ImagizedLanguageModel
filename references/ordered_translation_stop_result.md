# Preserving neural stopping removed every empty answer

On the same 64 FIT translations, retaining the original neural stop decision made all 42 previously empty answers nonempty. It produced **0/64 complete reference translations with EOS**, tied with both frozen controls. There were zero whole-wording gains and zero losses in either comparison. This closes the registered intervention. [Decision rule](ordered_translation_stop_protocol.md) · [Per-source results](evidence/ordered_translation_stop/result.json)

| Free output on 64 queries | Empty | EOS | Cap | Distinct answers | Median drawn cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neural stop, counted ink | 0 | 63 | 1 | 63 | 31 |
| Original counted writer | 42 | 64 | 0 | 22 | 0 |
| Original neural writer | 0 | 59 | 5 | 64 | 32 |

On the first repaired empty answer in FIT order, `tatoeba/4056`, the new writer produced “He is always dreaming applica” and stopped. The authentic translation reads “He's always running short of cash.” The original counted answer was empty, and the neural writer emitted “He is ascaile ernanceonc”. The archive contains the Chinese source, English reference and all three native outputs. [First repaired case](evidence/ordered_translation_stop/first_repaired.zip)

The ablation kept the original neural stop-versus-ink decision at each reached position. When that decision continued, the joined distribution chose among the ink glyphs. Completed blocks fed their actual pixels back into the predictor. Changing the emitted ink could therefore change later stop decisions. The run took 4.62 seconds on one CPU core. The frozen network had trained on all 64 queries, and the count bank excluded their components and duplicate complete surfaces. The endpoint was exact FIT wording. No semantic grades were collected. [Original counted comparison](ordered_translation_candidates_result.md) · [All new PNGs](evidence/ordered_translation_stop/pixels.zip)
