# Writing a pictured English definition from Chinese usage

These two checkpoints read a pictured Chinese headword and its usage, then write an English definition one glyph at a time. Both started from the same 3,842,258-parameter usage writer. The experiment asks whether seeing definitions for more Chinese headwords helps the writer express the intended sense. The broad fit saw 110,520 distinct headwords. The matched fit repeated entries for the original 9,520 headwords. [Training protocol](../../references/visual_dictionary_writer_protocol.md) · [Original writer](../visual_usage_writer/README.md)

## Run on CPU

Supply two grayscale PNGs, each 32 pixels high with one glyph per 32-pixel cell. Use `repeated` in the model path to run the other checkpoint. The trace records the physical length and whether the writer emitted EOS or reached its cap of 192 decisions.

```bash
python -m scripts.write_visual_usage \
  --model models/visual_dictionary_writer/broad --mode conditioned \
  --head head.png --example usage.png --output definition.png --trace trace.json
```

New input shapes use their actual pooled pixels and the original shared unknown embedding. The output vocabulary in both arms contains 145 trained glyph shapes plus EOS. During training, a target glyph outside that vocabulary receives the fixed physical escape probability, and its pixels enter the next teacher-forced step. Free generation chooses among the 145 output shapes and EOS. [Native inference implementation](../../ilm/visual_lm/usage_writer.py)

Two author-selected uses of 言 illustrate the ordinary CPU interface. Each fit wrote the same answer on both examples. [Original inputs, outputs and commands](examples/yan/README.md)

## Training exposure

Each fit made 3,296 dictionary updates and 824 usage updates. The broad fit used every dictionary pair once. The repeated fit completed five passes over the original dictionary, followed by 20,258 entries of the sixth pass. Both received the same 39,552 usage examples in the same order, covering all 36,808 original links before repeating 2,744. The corpus derives from English Wiktionary contributors via Kaikki and Wiktextract under CC BY-SA 4.0. [Source release and attribution](../../references/evidence/visual_usage_lexicon/preparation.json) · [Matched schedules](comparison.json)

| Dictionary training | Broad | Repeated |
|---|---:|---:|
| Distinct headword–definition pairs | 158,173 | 27,583 |
| Distinct pictured definitions | 124,431 | 24,463 |
| Dictionary presentations | 158,173 | 158,173 |
| Target events including EOS | 5,161,877 | 4,818,821 |
| Source cells using a new shape | 872 on 849 presentations | 0 |
| Target glyphs using the escape | 206 on 152 presentations | 239 on 151 presentations |
| Escapes as a share of target glyphs, excluding EOS | 0.00412% | 0.00513% |

The broad sources introduced 56 headword glyph shapes relative to the original embedding bank. The dictionary targets contained 47 distinct shapes outside the output vocabulary for the broad fit and 33 for the repeated fit. Each arm also saw 1,307,510 usage target events including EOS, all supported by the original motor. [Broad receipt](broad/fit.json) · [Repeated receipt](repeated/fit.json)

| Both training tasks combined | Broad | Repeated |
|---|---:|---:|
| Active fit wall time, seconds | 66.72 | 60.72 |
| Time between CUDA events around updates, seconds | 56.97 | 54.21 |
| Presentations per active fit second | 2,964 | 3,256 |
| Peak CUDA memory reserved, MiB | 576 | 566 |

Equal presentation counts produced different workloads. The broad arm processed 343,056 more unpadded target events and 1,297,833 more padded target positions. The receipts give encoder, decoder and cross-attention position counts for every update. Both fits ran serially on one RTX 4090 D under a two-CPU quota. [Broad update ledger](broad/training.jsonl.gz) · [Repeated update ledger](repeated/training.jsonl.gz)

## What the training probes measured

On 128 fixed original dictionary entries, mean next-event loss fell from 1.891 nats to 1.701 for broad training and 1.644 for repeated training. On 128 original usages it fell from 1.933 to 1.735 and 1.698, respectively. Each probe averages over the glyphs and EOS of each attached definition, then gives the 128 definitions equal weight. Complete meanings on held usages have a separate registered assessment. [Assessment protocol](../../references/visual_dictionary_writer_assessment_protocol.md)

To verify the source bindings, restored release files and every scheduled row address on CPU, run `python -m scripts.train_visual_dictionary_writer --verify`. Each arm’s training ledger records zero-based indices into the published TRAIN rosters. The broad dictionary indices continue from the original dictionary directly into the supplement in source order. [Trainer and verifier](../../scripts/train_visual_dictionary_writer.py)

An independent replay recovered all 8,240 update addresses and attention counts. CPU probe losses differed from their recorded GPU values by at most 0.0000085 nats per event. The public CPU CLI reproduced all four checked output PNGs and stop traces. [Training audit](../../references/evidence/dictionary_writer_training_audit/training.json) · [CPU CLI replay](../../references/evidence/dictionary_writer_training_audit/held_cli.json)
