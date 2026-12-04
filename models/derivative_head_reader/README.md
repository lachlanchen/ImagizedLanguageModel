# Recovering a base and affix from a pictured English word

Give the reader one trimmed, 24-pixel-high headword PNG. It asks the frozen optical derivation model for a base, prefix and suffix. When it can select a base and affix and find the base’s first WordNet definition, it writes the four-row evidence page that the definition writer accepts. [Method](../../references/derivative_head_only_protocol.md) · [Pretrained optical model](../../references/optical_word_derivation_result.md)

```bash
python -m scripts.read_derivative_head \
  models/derivative_head_reader/examples/starkly/head.png \
  --arm program --out-dir /tmp/starkly-program
```

The output directory contains the original `head.png` and `analysis.json`. A complete analysis with a renderable base sense also produces `page.png`. Add `--writer masked`, `--writer edit` or `--writer nearest` to apply an installed definition writer to that page and save its actual `answer.png`. The `--arm nearest` option independently switches the **headword reader** to retrieval. [Definition writer CLI](../../scripts/define_derivative.py)

## A FIT example

![Original headword, starkly](examples/starkly/head.png)

*Starkly* is the first row in the released definition training set. The program proposed `stark`, `st-` and `-ly`. Adding the suffix reproduces the head exactly. Adding the prefix gives `ststark`, four character edits away. The selected base’s first indexed sense is Princeton WordNet adjective 00556881. All four rows reproduce the training page byte for byte. The nearest control retrieved `star` and chose the same suffix. Its page therefore carries the astronomical noun sense 09444100. This single training example checks the interface. [Program page](examples/starkly/program.png) · [Nearest page](examples/starkly/nearest.png) · [Original-image and CLI replay](../../references/evidence/derivative_head_frontend/replay.json)

## Inputs and decisions

Each visible input cell is 16 by 24 pixels in the primary grayscale atlas. A head may contain 1–32 visible cells. `crop_head(page_png)` removes the other three rows and right-hand white padding from a native four-field PNG. The reader requires an exact optical match and reports unsupported inputs with `ValueError`. The packaged 32-pixel atlas reproduces all 95 original printable ASCII bitmaps used to bridge the two readers.

`Reader.load().predict(head_png, arm="program")` returns the three raw readings, the SHA-256 of every raw output tile, both reconstruction distances, the literal boundary matches and the selected fields. An output outside the ASCII atlas retains its tile hashes and has a null text reading. The base must be lowercase and differ from the head. The smaller character-edit distance chooses the affix. A literal prefix or suffix breaks a distance tie if only one candidate matches its boundary. An unresolved tie leaves the affix unset. The record retains individually resolved fields when the joint decision abstains. [Runtime](../../ilm/derivative_head_reader.py)

`read_base_sense(word)` looks up only the predicted base’s first indexed synset, in noun, verb, adjective, adverb priority order. It returns the wording and its part of speech, index rank and byte offset. An unavailable or unrenderable first sense leaves the page unavailable. Predicting a base and affix itself makes no dictionary query.

## Runtime and source credit

Use the project Python environment with NumPy, Pillow and RapidFuzz. Importing the original visual-model package also loads its Torch dependencies. Both lexical arms execute on CPU. The original authenticated 424,748-byte checkpoint includes book-derived forms and is kept on the training workstation. `--weights PATH` accepts the same weights with their sibling `fit.json`. Page construction uses the original Princeton WordNet archive at `data/raw/visual_action_semantics/wordnet.zip`. The example’s affix relation comes from the Wiktionary extraction, row 314806, etymology 1. [Data and attribution](../../references/affix_definition_data_result.md) · [WordNet license](../../references/evidence/affix_definition_data/WORDNET-LICENSE.txt)

On one pinned CPU, fresh CLI processes took 3.07 s for the program and 2.45 s for nearest, including model restore, WordNet lookup and file output. Peak process RSS was 733 and 738 MiB. Seven warm calls on *starkly* had median head-analysis times of 0.23 ms and 1.07 ms respectively. These timings describe this word and machine. [Measurement receipt](../../references/evidence/derivative_head_frontend/replay.json)
