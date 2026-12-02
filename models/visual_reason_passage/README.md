# Quote the explanation from a pictured English dictionary entry

The released PNG interface can answer from the pictured *Huevos* entry. The default reader quotes the source's reason for the island's name. The optional editor introduced an unsupported sporting career on this entry. The directory includes both original outputs. [Example PNGs](examples/Huevos/) · [All 48 unfamiliar entries and complete assessment](../../references/visual_boundary_origin_result.md)

```sh
python3 -m scripts.explain_pictured_origin --page models/visual_reason_passage/examples/Huevos/page.png \
    --question models/visual_reason_passage/examples/Huevos/question.png --output huevos-answer.png
```

This reader accepts a page with the headword on its first row, followed by the entry in aligned 32-pixel glyph cells. A second image supplies the fixed English question about the reason for the name or sense. Two fitted boundaries select an interval of word images. The output preserves the original strokes between them.

To reproduce the answer about *vinyl* from the repository root, run

```sh
python -m scripts.write_natural_reason --arm contextual \
  --page models/visual_reason_passage/examples/vinyl/page.png \
  --question models/visual_reason_passage/examples/vinyl/question.png \
  --output /tmp/why-vinyl.png
```

The emitted passage connects the Latin word for wine with ethyl alcohol. The model selected 14 of the 44 word images on that page. In a blinded assessment on 24 development families, all 24 quotations communicated the explanation. Copying the complete supplied paragraph also earned 24. On 14 multi-sentence sources the reader retained a median of 81.8% of the words, missing the registered 80% compression target. The fixed question and source selection limit the scope of the result. [Original answer](examples/vinyl/contextual.png) · [Full study](../../references/natural_reason_writing_result.md)

The minimal and contextual weights were learned on 662 training entries from English Wiktionary. Use `--arm minimal` for the shorter-target control. Source paragraphs and derived illustrations are attributed to Wiktionary contributors, distributed through Wiktextract and Kaikki under CC BY-SA 4.0. [Dataset attribution](../../datasets/ilm_etym/origin_reasons/README.md)
