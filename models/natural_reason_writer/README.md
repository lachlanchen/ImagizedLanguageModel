# Free writing from a pictured etymology paragraph

The 471,747-parameter recurrent writer can copy a word image from the input, emit one of 3,135 learned word images, or stop. Its word bank stores ink. Optical features come from the ink, the local shapes and their order. It accepts a headword row, a wrapped English source paragraph and a pictured explanation question in aligned cells. The renderer uses typeface fallback for other scripts quoted in the English sources.

```sh
python -m scripts.write_natural_reason --arm editorial \
  --page models/natural_reason_writer/examples/bleacher/page.png \
  --question models/natural_reason_writer/examples/bleacher/question.png \
  --output /tmp/free-bleacher.png
```

The common writer trained on the recorded reason spans of 662 entries. The source and editorial adaptations used identical draws from 31 checked entries. All three supplied zero complete explanations on the first 24 unseen development families. The editorial writer also scored zero on another 24. Its erroneous outputs are preserved here. A separate fitted passage reader can quote faithful complete explanations. [Study and original images](../../references/natural_reason_writing_result.md) · [Passage reader](../visual_reason_passage/README.md)

The source is English Wiktionary via Wiktextract and Kaikki, CC BY-SA 4.0. [Corpus and attribution](../../datasets/ilm_etym/origin_reasons/README.md)
