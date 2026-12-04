# Writing an English definition from a Chinese usage and a predicted word

The writer reads two grayscale PNG strips, a Chinese headword and its usage, and generates an English definition one glyph at a time. A word classifier scores 4,500 native English word surfaces from the pictured source. The decoder attends both to the original source and to one extra position containing the probability-weighted mean of the word vectors. It chooses each next glyph from 145 learned output shapes or EOS, with a maximum of 192 decisions. The predicted word is a hint. The decoder can write other words, repeat itself or stop before expressing the intended sense. [Registered architecture and training](../../references/visual_cue_writer_protocol.md)

```bash
python -m scripts.write_visual_cue \
  --model models/visual_cue_writer/genuine \
  --head head.png --example usage.png \
  --output answer.png --trace trace.json
```

Use `models/visual_cue_writer/exchanged` for the matched control. The CLI runs on CPU and accepts the original 32-pixel-high, tile-aligned grayscale strips. The trace includes the end condition, length, highest-scoring cue’s tile hashes and its weight in decoder memory. Both checkpoints contain the physical input inventory and trained outputs.

## Matched training

Both arms restored the 3,842,258-parameter visual usage writer and added the same word classifier, trainable cue vectors and layer normalization, giving 5,575,142 trainable parameters each. Both were fine-tuned on all 36,808 training attachments. Across 2,048 updates, each arm saw 49,152 ordinary source–gloss presentations and 32,768 paired presentations, with 2,579,475 target glyph or EOS events. Of 57,389 supervised cue events, 24,621 were shared-translation examples with identical labels in both arms. On the remaining events the genuine arm received its attached word and the exchanged arm received the other usage’s cue from the same headword. Each received the original complete gloss. Every matched batch had the same source order, gloss targets, learning rates and cue-label frequencies. The initial state and schedule hashes matched. [Exposure and receipt comparison](comparison.json)

| Fixed training probe, 128 paired usage records | At initialization | Genuine terminal fit | Exchanged terminal fit |
| --- | ---: | ---: | ---: |
| Selected the attached word | 0 | 126 | 7 |
| Selected the other usage’s word | 0 | 1 | 96 |
| Mean full-gloss cost, nats per event | 1.915 | 0.515 | 0.649 |

The probe uses the first 128 sides of the training pairs in release order. Links may recur across pairs. Full-gloss cost uses the correct preceding glyphs and the model’s own predicted cue. These training measurements describe the response to supervision. Complete meaning on unfamiliar usages requires the separate masked assessment. [Genuine fit](genuine/fit.json) · [Exchanged fit](exchanged/fit.json) · [Assessment protocol](../../references/visual_cue_writer_assessment_protocol.md)

Both terminal fits finished on one RTX 4090 D, taking 33.42 and 34.17 seconds of active fit time respectively. Peak reserved GPU memory was 592 MiB. The service used at most two CPUs and released the card after both arms. Each arm’s terminal optimizer checkpoint retains its own sampling cursor, training records and random states. A synthetic interrupted-fit check recovered identical weights and numerical records and rejected an exchanged-arm restore of a genuine checkpoint. The original Kaikki source consists of English Wiktionary contributions, distributed under CC BY-SA 4.0. [Checkpoint verification](checkpoint_checks.json) · [Tests](../../tests/test_visual_cue_writer.py) · [Data provenance](../../references/kaikki_chinese_senses_result.md)

On all 408 development usages the genuine model wrote its top cue 84 times and the exchanged-label model three times. Only two genuine predictions were present in the attached definition, and one of those appeared in its reply. In two separate 言 examples, both arms' original free PNGs and cue traces can be replayed from the pictured inputs. [Development word readback](../../references/visual_cue_word_trace_result.md) · [Yan examples](examples/yan/README.md) · [Independent CPU replay](../../references/evidence/matched_cue_writer_audit/held_cli.json)

Two independently masked model reviewers each credited zero complete supported meanings among 64 usages for the genuine fit, the exchanged-label fit, the exchanged-input control and the earlier free writer. Whole-gloss retrieval earned three credits from each reviewer on the same usages. All five methods scored zero on both usages of a headword across 32 heads. The genuine fit gained zero and lost three against retrieval, a difference of −4.69 percentage points with a paired headword-bootstrap interval from −10.94 to 0. The first loss was 炭 in 笨炭. Both reviewers agreed on all 315 distinct cards' whole-meaning judgments. The registered development criterion failed and the test partition remains sealed. [Masked assessment](../../references/evidence/visual_cue_assessment/result.json) · [Original first-loss images](../../references/evidence/visual_cue_assessment/specimens.zip)
