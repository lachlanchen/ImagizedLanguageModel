# Selective use of a local vision-language model for pictured Egyptian

Two masked model readers credited two of the small writer’s 48 German translations, one in each cohort. Both were complete training translations copied for a new source. Qwen3-VL 8B earned zero complete translations on the same 48 source PNGs. A rule fixed before assessment used the small model on four sources and Qwen on the other 44. It kept the development success and lost the test success. The three systems therefore earned **2/48, 0/48 and 1/48** respectively. [Decision rule](tla_translation_release_protocol.md) · [Independent reference-assisted judgments](tla_translation_assessment_result.md) · [Joined routing and cost receipt](evidence/tla_translation_routing/result.json)

| Result on fixed panels | Development | Test |
| --- | ---: | ---: |
| Sources | 24 | 24 |
| Local vision-model calls avoided | 3 | 1 |
| Complete meaning, small writer / Qwen / selective rule | 1 / 0 / 1 | 1 / 0 / 0 |
| Selective rule vs Qwen, gains / losses | 1 / 0 | 0 / 0 |
| Selective rule vs small writer, gains / losses | 0 / 0 | 0 / 1 |
| Mean Unicode chrF2, small writer / Qwen / selective rule | .274 / .152 / .186 | .213 / .153 / .163 |

The rule compares the optical words at the two ends of the query with those in its closest training sentence. It used the small writer for the development line about stopping to keep watch. On the test line introducing another matter, it called Qwen, whose answer introduced a house and its builder. The copied German heading conveyed the editorial meaning. Each paired decision is linked to the source, the selected PNG, both readers’ whole-meaning decisions and the wording score. [Original specimens](evidence/tla_translation_assessment/specimens.zip) · [Per-source decisions](evidence/tla_translation_routing/rows.jsonl.gz)

Replaying the small writer and route on one CPU core took 0.099 seconds for all 48 requests with the model loaded. Its three inference files occupy 5,463,276 bytes, in addition to the runtime. Prompt evaluation and decoding took 35.071 seconds across 47 returned Qwen requests on one RTX 4090 D. The four calls avoided by the replay accounted for 2.783 of those seconds. Two responses reached the token cap. The final test request hit the 10 GiB host memory ceiling and contributed an empty failed answer with unknown inference time. All 48 sources contribute to the meaning scores. Timing the saved branches uses the recorded calls. Model loading, the cost of training Qwen and end-to-end serving time at matched quality remain outside that estimate. [Qwen service and resource evidence](tla_qwen_translation_result.md) · [Small-model fit and assets](../models/tla_analogical_writer/README.md)

The assessment concerns segmented renderings of edited hieroglyphic texts and uses the scholarly German translations as an aid to two model readers. Both gave the same 144 whole-meaning decisions on the distinct cards. Public-corpus pretraining exposure of the larger model is unknown. The small writer made no edit on any of the 128 source images. An exhaustive search and an independent inverse search found zero admissible witnessed edits across every training template. This limits the usefulness of improving template choice alone. [Coverage of all templates](tla_all_templates_result.md) · [Original alignments and corpus split](tla_translation_data_result.md)

## Running the policy

The command accepts a native 32-pixel-high TLA source strip. For the larger-model branch it calls a local Ollama service with the registered Qwen model installed. The returned trace gives the branch, template address, stopping status and output digest. The standalone CLI reproduced the original PNG from one example of each branch with a restored small model and a loopback replay of the original Qwen HTTP response. [CLI source](../scripts/translate_tla_assisted.py) · [Deployment replay](evidence/tla_translation_route_cli/receipt.json)

```sh
python -m scripts.translate_tla_assisted --source inscription.png --output german.png --trace decision.json
```
