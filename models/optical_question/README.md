# Answer a pictured question about an English word origin

The input is a 32-pixel-cell question strip and a pictured entry with labelled rows. The local convolutional question reader has 58,084 learned parameters and the source writer has 696,309. The four pictured cues choose the full account, earlier word, source language or recorded gloss. The writer reads the entry again at each output step. It can copy arbitrary pixels within a selected value. Literal output uses a finite glyph atlas. The model accepts English and traditional Chinese instructions and answers in the terminology of an English dictionary.

```sh
python -m scripts.write_pictured_origin_prose \
  --question-reader models/optical_question/ordered.safetensors \
  --page models/optical_question/examples/en-pass/page.png \
  --question models/optical_question/examples/en-pass/question.png \
  --output /tmp/ilm-mckeever.png
```

The same page and a rephrased question in `examples/en-miss` give the incorrect reply “Not recorded.” A typed question can be supplied with `--question-text`. The reader recognized 11 of 24 fresh question wordings. The [full evaluation](../../references/optical_question_result.md) includes every wording and both successful and unsuccessful original outputs. The primary origin writer remains available independently.
