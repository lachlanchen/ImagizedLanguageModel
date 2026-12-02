# A free visual writer trained with a one-glyph crop

The model learns how much of the probability at each copy location goes to the whole pictured word or the same ink with its last glyph removed. Its input is an aligned English dictionary page and the pictured naming question. Training begins at the common image writer and uses nine ordinary training examples and three checked explanations per minibatch. The crop adds 65 parameters. The output atlas comes from the common writer in the same repository.

```sh
python -m scripts.write_natural_reason --arm crop \
  --page models/visual_suffix_writer/examples/serrano/page.png \
  --question models/visual_suffix_writer/examples/serrano/question.png \
  --output /tmp/serrano.png
```

The writer produced nine complete explanations on 24 additional development families. The matched whole-run writer produced one. All nine complete replies reproduced contiguous source ink. The answers on *serrano* preserve the correct Mexican states under the crop-trained writer and replace Hidalgo with “green” under the control. On *Hijra* the crop-trained writer claims the flight went through Latin. All five original arms and their failures are preserved. Sources and derived page illustrations are attributed to English Wiktionary contributors via Wiktextract and Kaikki, CC BY-SA 4.0. [Measurements and limits](../../references/visual_suffix_writing_result.md) · [Raw successful reply](examples/serrano/crop.png) · [Raw failure](examples/Hijra/crop.png)
