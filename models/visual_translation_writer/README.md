# Translating a pictured Chinese sentence into English glyphs

These checkpoints read one Chinese PNG strip and write an English translation a glyph at a time. Both learned from the same 59,898 bilingual training links. For the **genuine** checkpoint, an auxiliary objective aligned the Chinese sentence with the vector of its attached English translation. For **permuted**, the vector came from another row of the same domain and duplicate weight, subject to the coincidences below. Both decoders learned from the complete, correctly attached English glyph sequence throughout training. [Preregistered fit](../../references/visual_translation_writer_protocol.md)

## Translation results

On 256 reserved Chinese inputs, the genuine encoder ranked the attached English translation group first **207/256** times (126/128 Tatoeba, 81/128 Kaikki). The permuted encoder ranked it first **3/256** times (2/128 and 1/128). Each encoder ranked 128 candidate groups within the source’s domain by cosine similarity, taking the highest score among a group’s attested English alternatives. An independent calculation reproduced all 512 ranks. [Ranking scores](../../references/evidence/visual_sentence_translation_assessment/scores.json) · [Independent recount](../../references/evidence/visual_sentence_translation_assessment/rank_recount.json)

**Both masked model reviewers credited 0/32 complete translations to the genuine free writer, the permuted free writer and the genuine writer with translation memory (hybrid).** Semantic nearest-neighbour retrieval earned 1/32 from each reviewer. For 人无法长生不死。 it retrieved “Nobody can avoid death.” The hybrid wrote “No one wone is not death.” It missed the registered criterion for improving on retrieval and exchanged inputs. Across all 256 sources, the genuine writer reproduced an attached English translation exactly on three, the permuted writer on one and the hybrid on two. The 32-source meaning panel contained 16 sources per domain, selected before fitting from this internal reservation. [Masked assessment and ballots](../../references/visual_sentence_translation_assessment_result.md) · [Original source and answers](../../references/evidence/visual_sentence_translation_assessment/specimens.zip)

A separate local Qwen3-VL 8B Instruct comparison used those same 32 sources. One masked model reviewer, who had already sealed a student ballot, credited **23/32** complete translations from the original Chinese PNGs (15 Tatoeba, 8 Kaikki) and **27/32** from the corresponding typed Chinese (16 and 11). Qwen generated UTF-8 text that was then rendered for review. Its pretraining exposure to these sources is unknown. [Qwen protocol, results and specimens](../../references/qwen_pictured_translation_result.md)

The genuine encoder’s ranking also depended on the typeface. On the same 32 sources, it ranked the attached English group first on **27/32** original Noto Sans CJK TC strips and **1/32** raw Noto Serif CJK TC strips. Mapping each Serif tile to its nearest prototype in the fixed training glyph bank recovered **25/32** first-place ranks. This diagnostic evaluated encoder ranks only. [Cross-font experiment and independent rank checks](../../references/visual_translation_cross_font_result.md)

## Run on CPU

To translate typed Chinese, run the following command from the repository root. It renders the source in the training typeface and saves the input PNG, native English output and a JSON readback that flags ambiguous glyphs. Use `--mode free` for the student alone or `--mode hybrid` to add translation memory. [Typed-to-PNG CLI](../../scripts/translate_visual_text.py)

```sh
python -m scripts.translate_visual_text '他一言不發，默默離開了會場。' \
  --mode hybrid --input-png source.png --output translation.png --readback translation.json
```

The hybrid wrote “He went away without saying a word.” for this author-selected example, capturing the silence and departure while omitting the venue. For 他直言這個計畫還不成熟。 it wrote “He is not common sense.” and missed the statement about the plan. Both original source strips, free answers and hybrid answers are available. [Two 言 examples with authentic output PNGs](examples/yan/README.md)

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

One GPU0 service ran both fits in sequence with a two-CPU quota, zero swap and a 7 GiB host limit. The teacher’s original cache production and the subsequent held evaluation are separate costs. These probe values describe teacher-forced prediction and vector alignment on training links. [Genuine fit receipt](genuine/fit.json) · [Permuted fit receipt](permuted/fit.json) · [Shared comparison receipt](comparison.json) · [Assessment protocol](../../references/visual_sentence_translation_assessment_protocol.md)
