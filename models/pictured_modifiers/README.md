# Reading contrasted historical requests

Three fitted CPU readers interpret an aligned question image before a shared writer produces its answer image. Each classifier predicts one of twelve operations. The writer, calibrated cue indices, and historical specimen images in the structured input page stay the same across the comparison. The production CLI uses the earlier fragment reader by default.

Replay the incorrect second answer on 寮 with the ordered classifier from the repository root.

```sh
python -m scripts.write_character_history \
  --modifier-model models/pictured_modifiers/ordered.npz \
  --page models/pictured_modifiers/examples/zh-miss/page.png \
  --question models/pictured_modifiers/examples/zh-miss/question2.png \
  --output /tmp/ilm-modifier-replay
```

The request asks for bronze and excludes oracle. Open `answer.png` to see the repeated oracle form. The output directory also contains the original inputs, the cue image selected by the reader, the classifier and writer hashes, and the writer's sequence of decisions. Substitute `local.npz` or `pooled.npz` to compare the matched fits. Omitting `--modifier-model` runs the deployed reader. [Correct paired Chinese replies](examples/zh-pass/) · [Incorrect Chinese replies](examples/zh-miss/) · [Full measurements](../../references/pictured_modifier_result.md)

The ordered model correctly identified both requested operations on 8/20 English and 6/20 Chinese contrast pairs. The four stage-selection frames per language are reused with three different pairs of stage names. The reader assumes exact glyph bitmaps in the supported print style and uses an annotated alias lexicon. Ordinary free-form conversation, new fonts and independent historical explanation have separate evidence requirements.
