# Translating a pictured Chinese sentence into English glyphs

These checkpoints read one Chinese PNG strip and write an English translation a glyph at a time. Both learned from the same 59,898 bilingual training links. For the **genuine** checkpoint, an auxiliary objective aligned the Chinese sentence with the vector of its attached English translation. For **permuted**, the vector came from another row of the same domain and duplicate weight, subject to the coincidences below. Both decoders learned from the complete, correctly attached English glyph sequence throughout training. [Preregistered fit](../../references/visual_translation_writer_protocol.md)

## Run on CPU

Supply a grayscale PNG with height 32 and one 32-pixel-wide cell per glyph. Interior spaces are cells. The free decoder takes only the pictured Chinese sentence and its checkpoint. This example uses the first admitted training source included with the model.

```sh
python -m scripts.write_visual_translation \
  --model models/visual_translation_writer/genuine --mode free \
  --source models/visual_translation_writer/fit_replay/source.png \
  --output translation.png --trace translation.json
```

The output preserves the native English ink. The trace reports the number of drawn cells and whether the model chose EOS. After drawing 192 cells, the decoder gets one final chance to end. A further ink choice marks the response capped. The same command accepts the `permuted` directory. Both terminal checkpoints were loaded in fresh CPU processes and their PNGs and stops matched the in-process native decoder. [Genuine sample](fit_replay/genuine.png) · [Permuted sample](fit_replay/permuted.png) · [Shared source](fit_replay/source.png)

```python
from pathlib import Path
from ilm.visual_lm.translation_writer import Translator

runtime = Translator.load("models/visual_translation_writer/genuine")
state = runtime.condition(Path("source.png").read_bytes())
source_vector = state.vector              # 1,024 unit-normalized float32 coordinates
logits = runtime.next_logits(state, ())   # empty English prefix
masses, escape = runtime.next_probabilities(state, ())
answer_png, stop, length = runtime.free(state)
```

The order of both arrays is `runtime.labels`, with EOS first and 120 pictured English tiles following it. A prefix is a sequence of native tile SHA-256 keys, each computed on the 1,024 row-major bytes of inverted grayscale ink. The known-event masses sum to one minus the physical escape probability. Greedy writing chooses among the known events. [Model implementation](../../ilm/visual_lm/translation_writer.py) · [Separate retrieval and count-supported decoder](../../references/visual_translation_memory_protocol.md)

## What was trained

Each student has 6,901,113 parameters initialized from scratch. Its transformer encoder and decoder each have three layers of width 256. Input cells combine their shared pixel projection with a shape embedding. Unseen source cells retain their own pixels and use a common unknown embedding. The encoder’s mean unpadded state predicts a unit vector. A learned projection of that prediction supplies an extra decoder memory position. The encoder needs no English input or external teacher during free translation.

The FIT split contains 31,181 Tatoeba links and 28,717 English Wiktionary links from Kaikki, with 55,671 distinct Chinese strips and 45,040 distinct English target strips. The original duplicate weights give each distinct Chinese image a total weight of one. At each update, both arms used the same Chinese and English images, weights and row order. Each fit completed eight shuffles, 7,488 optimizer steps, 479,184 link presentations and 15,400,160 target glyph or EOS events. The control permutation preserved the exact within-domain weighted vector frequencies. Three singleton rows kept their own donor address. Seven assignments in total kept the same vector index. [Training corpus and attribution](../../references/bilingual_sentence_supervision_result.md) · [Partition and independent recount](../../references/visual_translation_partition_result.md)

The full-precision English targets came from the sealed BGE-M3 cache. Both arm receipts bind a single index containing the original FIT row IDs, Chinese and English tile sequences, cache indices, weights and permutation. The separate retrieval package uses one float16 vector per distinct pictured English sequence. Teacher pretraining overlap with the original materials is unmeasured. [FIT vector and surface index](fit_index.jsonl.gz) · [Full-precision cache verification](../../references/bilingual_sentence_cache_result.md) · [Portable retrieval index](memory/index.json)

## Training probes

The fixed probe used 128 regularly spaced FIT rows and their original source weights. Both students started at 5.6252 nats per glyph or EOS and −0.0067 mean cosine to the true English vector. The independent audit reproduced all 128 terminal probes and the matched row schedules. [Training and projection audit](../../references/evidence/visual_translation_audit/training.json)

| Terminal FIT measurement | Genuine | Permuted |
|---|---:|---:|
| Translation loss, nats per event | 0.6967 | 0.8334 |
| Cosine to the **true** English vector | 0.7783 | 0.6305 |
| Cosine to the vector assigned for training | 0.7783 | 0.6429 |
| Active fit time, seconds | 135.10 | 135.68 |
| CUDA time around updates, seconds | 118.61 | 118.83 |

One GPU0 service ran both fits in sequence with a two-CPU quota, zero swap and a 7 GiB host limit. The teacher’s original cache production and the subsequent held evaluation are separate costs. The FIT measurements establish training alignment and teacher-forced prediction. The separately reserved assessment tests whether a reader can recover the whole Chinese meaning from an independently written English answer. [Genuine fit receipt](genuine/fit.json) · [Permuted fit receipt](permuted/fit.json) · [Shared comparison receipt](comparison.json) · [Assessment protocol](../../references/visual_sentence_translation_assessment_protocol.md)
