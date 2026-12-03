# CPU replay of the pictured word planner

Restoring the released planner reproduced the native answer PNGs for all 408 planned definitions and all 408 retrieval definitions on the 204 registered DEV headwords. The frame, selected pictured word and scores matched each planned trace. All 408 source-exchange records pointed to the replayed answer for the other usage of the same head. All 408 prior drafts retained the original writer's PNG bytes, lengths and stop markers. Four separate public CLI invocations covered both usages of the first roster head in planned and retrieval modes. Their PNG files and traces also matched. [Receipt and four CLI checks](replay.json) · [Replay implementation](../../../scripts/replay_usage_planner.py)

The source projection contains headword and example PNG addresses, opaque IDs and prior conditioned drafts. All 204 headword addresses and 408 example addresses matched the independent source reservation. The new writer receives only the pictured headword and one example. The replay compared each output's exact TRAIN-membership flag with 13,324 distinct gloss images from the 36,808-link release. The separately qualified cue supervision covers 968 TRAIN links and 177 pictured heads. This CPU verification used previously assessed DEV sources. It measures reproducibility; meaning judgments belong to the separate masked study. [Source projection](../kaikki_word_plan_inputs/sources.json) · [Cue qualification](../../kaikki_translation_cues_result.md) · [Assessment registration](../../visual_usage_planner_assessment_protocol.md)

Run the replay from the repository root with the published seal.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m scripts.replay_usage_planner \
  --freeze-sha256 9831e3e3d37320286a56f8df8fdb0ba70ab710c858f32029adee60683780defd
```
