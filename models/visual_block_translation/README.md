# Chinese-to-English translation through ordered image blocks

This checkpoint takes a grayscale strip of 32×32 Chinese glyphs and writes a strip of English glyphs. Its English image codec represents four consecutive cells with one learned 64-coordinate vector. The Chinese predictor supplies a new vector for each block. After drawing four cells, it re-encodes the emitted pixels for use in the next prediction. The motor can draw 120 English glyph shapes and choose EOS.

```sh
python -m scripts.write_visual_block_translation \
    --source source.png --output answer.png \
    --trace events.json --blocks predicted.npy
```

The input is one 32-pixel-high, unpadded, 8-bit grayscale PNG with up to 256 cells, written with dark ink on white. The trace lists events in emitted order. Index zero is EOS. If the motor chooses another glyph after 192 drawn cells, the trace records that decision and reports `cap`. An empty answer is a white 1×32 PNG. The NumPy file stores the original predicted vectors in order. [First FIT source](fit_replay/source.png) · [Actual CPU output](fit_replay/answer.png) · [Event trace](fit_replay/trace.json)

The author-selected 言 examples show the complete native outputs for two further pictured sentences and an isolated CPU deployment check. [Original pictures, optical readbacks and deployment receipt](examples/yan/README.md)

## What each stage learns

The English-only codec maps four ordered optical features, including explicit EOS and terminal filler, through a joint bottleneck. A shared motor reads the whole vector and scores every position. The Chinese predictor initializes its source encoder from the genuine translation student. A new causal decoder learns the English block sequence from Chinese pixels, with both native glyph cross-entropy and distance to the authentic English block vectors. The original sentence-vector teacher and English candidate lists are absent from this model. [Training protocol](../../references/visual_block_translation_protocol.md) · [FIT cohort](../../references/visual_translation_partition_result.md)

Both stages saw eight passes over all 59,898 original FIT pairs, retaining the linked-source weights. In each stage this supplied 479,184 row presentations and 15,400,160 glyph and EOS events. The codec reconstructed 58,112 of 59,898 complete FIT translations including EOS. It recovered 501,257 of 503,432 blocks, 1,922,350 of 1,925,020 valid positions, and 59,820 of 59,898 EOS events. The codec receipt retains the positions and predicted events for every missed translation. This measures reconstruction given the authentic English image. Translation from Chinese requires the predictor to supply each block. [Codec fit and errors](codec_fit.json) · [Predictor fit](fit.json)

The 288,996-parameter codec took 3,744 optimizer steps. The 6,455,616-parameter predictor took 7,488 steps with the codec frozen. In epochs two through eight, 775,399 of 3,104,738 eligible preceding blocks used the model’s decoded and re-encoded proposal in place of the authentic block. The serial invocation took 155.3 seconds on one RTX 4090 D with two CPU threads. Peak reserved GPU memory was 452 MiB. A fresh CPU process reproduced the first FIT output PNG, terminal decision and every predicted block vector. [Codec ledger](codec_training.jsonl.gz) · [Predictor ledger](predictor_training.jsonl.gz)

## Translation results

On 128 external Mandarin sentences, the ordered writer emitted EOS on 99 and reached the 192-cell cap on 29. It reproduced zero complete reference translations. When supplied with the authentic English images, the same frozen codec reconstructed 130 of 142 target images exactly, including at least one translation for 116 of the 128 sources. On the earlier internal cohort, it reconstructed 262 of 271 supplied English images and produced zero exact translations from 256 Chinese inputs. [Independent native scores](../../references/evidence/visual_ordered_translation_assessment/scores.json)

The two separately masked model reviewers each credited **0/32 complete external translations** from the ordered writer, 0/32 with exchanged input, 1/32 from the preceding free writer and 1/32 from its memory-assisted decoder. Both earlier writers succeeded on the same sentence. The registered improvement criterion failed. Both reviewers had graded related evaluations, and the primary reviewer contributed a conditional proof about this architecture. [Meaning assessment](../../references/visual_ordered_translation_assessment_result.md) · [Original loss specimen and controls](../../references/evidence/visual_ordered_translation_assessment/specimens.zip)

The Chinese source still influenced the first four English glyphs. With empty English history, 32/128 actual sources produced the canonical opening exactly, compared with 1/128 after a fixed source exchange. Target-event loss was 2.708 versus 6.683 nats per glyph. This exploratory comparison used only the archived opening vectors and the frozen motor. [Opening-block comparison](../../references/ordered_translation_opening_result.md) · [Predictions under authentic preceding blocks](../../references/ordered_translation_paths_result.md) · [Independent training recount](../../references/evidence/ordered_translation_training_audit/README.md)

## Diagnostic interface

Load `BlockTranslator` from `ilm.visual_lm.ordered_block_translation` with the model directory. `generate(source_png)` performs free translation. `reconstruct(target_png)` supplies the English image to the codec. `diagnose(source_png, target_png)` also predicts each block under the authentic preceding English blocks. Its `gold_blocks` and `predicted_blocks` are 64-dimensional. The aligned `logits` and `predicted_logits` give all 121 scores for each of the four positions. The joint motor scores all four at once. An intervention on the local visible prefix therefore leaves its scores unchanged.

In `target_indices`, zero denotes EOS, −1 denotes filler, and −2 identifies an English tile outside the motor inventory. Unknown target tiles retain their actual intensities in the encoder. The `valid` mask includes every authentic cell and EOS. The oracle draws from all four motor decisions in every supplied block and reports `no_eos` if the stream ends before a stop. Long targets retain all authentic vectors. `length_censored` marks rows beyond the 192-cell output limit and `predicted_valid` marks the available predictor positions. [Runtime](../../ilm/visual_lm/ordered_block_translation.py)
