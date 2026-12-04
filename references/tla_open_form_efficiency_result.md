# Reading an unfamiliar pictured Egyptian word on a CPU

A CPU reader trained on 64,522 annotated word occurrences identified 186 of 661 previously unseen spellings by their ordered signs and neighbouring words. Looking up the training spellings at minimum sign-edit distance recovered 225. Both methods recovered edition lemma IDs on words where the original reader abstained. On the 2,578 familiar word occurrences, each method reproduced every field of the original reader’s answer. [Training and model](../models/tla_open_spelling_reader/README.md) · [Independent six-way assessment](tla_open_form_assessment_result.md)

| Exact edition lemma on unseen spellings | Development | Test |
|---|---:|---:|
| Enrolled occurrences | 330 | 331 |
| Ordered sign sequences and context | 88 | 98 |
| Nearest training spelling | 111 | 114 |
| Unordered signs and context | 54 | 44 |
| Context alone | 0 | 0 |
| Edition lemma absent from the training inventory | 105 | 103 |

The prespecified comparison required the ordered reader to beat both the nearest-spelling and unordered-sign controls on each split. It beat the unordered reader on both and lost to nearest spelling on both. Only nine of the 661 words contained a sign shape absent everywhere in training, and all nine identifications were wrong. The inputs are segmented modern typesettings of the Earlier and Late Egyptian editions. The source lines had previously been used in translation studies. [Study design](tla_open_form_assessment_protocol.md) · [Independent recount](evidence/tla_open_form_assessment/recount.json) · [Carrier-level data limits](tla_document_partition_result.md)

## How much weight to give a reading

At the prespecified 0.50 marginal-probability threshold, the ordered reader showed 150 of its 661 suggestions. Of those, 89 agreed with the edition and 61 were wrong. At 0.90 it showed 20 suggestions and was wrong on four. The first correct development example illustrates the distinction between identifying a word and analysing its grammar. The reader recovered the pictured word’s lemma *ꞽꜣ.t* (20120) and the associated dictionary entry, but gave a plural grammatical analysis where the edition marks a pronominal state. The demonstration pages retain the original pictures, alternatives and probabilities for the first correct and incorrect identification on each split. [Confidence table and coverage at all six thresholds](evidence/tla_open_form_confidence.json) · [Four interlinear examples](../models/tla_open_spelling_reader/examples/unseen/README.md)

The standalone interlinear command accepts a line PNG or space-separated hieroglyphs. The published examples use the ordered model. Use `--mode nearest` for the method with the highest all-occurrence accuracy in this comparison.

```sh
python -m scripts.explain_tla_open_form \
  --source models/tla_open_spelling_reader/examples/unseen/dev_correct.png \
  --mode nearest --output reading.html
```

## Choosing from the same eight lemmas

One unseen word from each of 48 prespecified components supplied a separate comparison with Qwen3-VL 8B. The native reader first ranked the lemmas. Qwen received the original line and focal word images, the position, and the same eight candidate IDs with their stored dictionary records in shuffled order. All 48 replies were valid letters. The edition ID was available in 27 lists. The CPU model made eleven correct selections that Qwen lost, and Qwen corrected zero native errors. [Requests and letters](tla_open_form_qwen_result.md) · [Joined word ledger](evidence/tla_open_form_qwen_assessment/rows.jsonl.gz)

| Same-word comparison | Development | Test | Combined |
|---|---:|---:|---:|
| Words | 24 | 24 | 48 |
| Edition lemma among eight | 13 | 14 | 27 |
| Native first choice correct | 10 | 9 | 19 |
| Qwen choice correct | 4 | 4 | 8 |
| Cumulative native request time (s) | 0.130 | 0.125 | 0.256 |
| Cumulative native + preparation + Qwen time (s) | 41.468 | 34.893 | 76.362 |

The extra model increased measured serial request time by a factor of 298.8. Across the 47 requests after the first, the corresponding totals were 0.248 and 71.939 seconds, a factor of 290.0. Both pipelines include the same CPU reading of the complete line. The full comparison includes image and option preparation and the local GPU request, including its first model load. CPU reader restoration took a separate 1.491 seconds. The GPU model occupied 10,210,393,456 bytes of device memory. The measurements cover serving these supplied options. Training compute, energy, free translation and open-ended language understanding require separate comparisons. [Paired counts and timing](evidence/tla_open_form_qwen_assessment/result.json) · [Service and resource measurements](tla_open_form_qwen_result.md)

The deployed CPU bundle uses 10,384,999 bytes of project files plus its Python dependencies. A separate Lean proof identifies when the spelling scorer can infer the scores of untouched training analyses from their prior frequencies. On 32 training-derived novel forms, the sparse implementation exactly reproduced 412,672 tuple probabilities while evaluating 103,183 tuple scores in the spelling and context calculation. Complete warm calls took a median 124.94 ms per 32 lines, compared with 120.22 ms for dense scoring. Direct timing therefore favoured dense scoring in this implementation. [Isolated CPU replay](evidence/tla_open_spelling_cli/replay.json) · [Proof, algorithm and paired timings](tla_open_spelling_certificate.md)
