# An Egyptian title and a personal name

The writer joined two training phrases to produce “Der Aufseher der Totenpriester Anch-Schepseskaf.” The scholarly translation of the pictured title and name has the same wording and final full stop. The first four German words came from Earlier Egyptian training row 2974. The name came from row 1970. Their combination was absent from all 12,712 training targets. The exact-spelling model produced the same answer. [Source strip](source.png) · [Native answer](context.png) · [Complete model trace and word addresses](context.json)

The intact nearest training sentence read “(Die Domäne) Meret-Heiligtum des Schepseskaf.” The source shown here is development row 3746, selected retrospectively as the sole exact phrase output among 522 held sentences. It fell outside the two masked meaning panels. [Nearest reply](nearest.png) · [Cohort and selection](../../../../references/tla_phrase_assessment_protocol.md)

From the repository root, reproduce the contextual answer with the public CPU command.

```sh
python -m scripts.write_tla_phrases \
  --source models/tla_phrase_writer/examples/title/source.png \
  --mode context --output title.png --trace title.json
```

The Thesaurus Linguae Aegyptiae supplies the sign sequences and German translation in *Original Earlier Egyptian sentences*, corpus v18 premium v1.1. The image strips render its signs and the model's answers on a square grid. The edition and these derivatives are available under CC BY-SA 4.0. [Edition and contributor credits](https://huggingface.co/datasets/thesaurus-linguae-aegyptiae/tla-Earlier_Egyptian_original-v18-premium) · [License](https://creativecommons.org/licenses/by-sa/4.0/)
