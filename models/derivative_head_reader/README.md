# Recovering a base and affix from a pictured English word

Give the reader one trimmed, 24-pixel-high headword PNG. The default joint reader proposes a base and signed affix together. The literal option restricts it to stripping the affix. The program and nearest options restore the earlier model and query its three pictured relations separately. A resolved base and affix, together with the base’s first WordNet definition, supply the four-row page for the definition writer. [Joint reader and its training data](../pictured_head_analysis/README.md) · [Earlier model](../../references/optical_word_derivation_result.md)

```bash
python -m scripts.define_from_head \
  models/derivative_head_reader/examples/starkly/head.png \
  --arm joint --out-dir /tmp/starkly-joint
```

Use `--arm joint|literal|program|nearest` to select the head analysis. The output directory contains `head.png` and `analysis.json`. A complete analysis with an indexed, renderable base sense also writes `page.png` and identifies the WordNet part of speech, rank and synset offset. To generate a definition from this page, add `--writer masked`, `--writer edit` or `--writer nearest`. A successfully restored writer saves its actual `answer.png`. If the requested weights are unavailable, the trace lists the missing files and the recovered page remains available. [Unified CLI](../../scripts/define_from_head.py) · [Four-field writer](../../scripts/define_derivative.py)

Both joint and literal reproduced the authentic *starkly* evidence page. Two fresh joint runs, including startup, inference, WordNet lookup and file output on one pinned CPU, took 0.28–0.33 s and peaked at 84 MiB RSS. Loading the earlier visual package first and running the identical joint analysis took 2.03–2.55 s and 645 MiB. The original program CLI on the same input took 2.25 s and 660 MiB in this run. The joint and literal commands completed without importing Torch. These are single-word measurements with a warm filesystem. [Paired runtime and output checks](../../references/evidence/headword_page_cli/replay.json)

## Recovery on held lexical families

After excluding whole families whose head or base occurred in the earlier word graph, the joint reader recovered the supplied base and signed affix on **280/349 DEV** and **310/384 TEST** requests. Literal stripping recovered 203 and 227, the older program 96 and 126, and nearest zero on both. For all 2,694 exact method–request results across the full cohorts, looking up the base’s first sense reproduced the original four-field page byte for byte. This assessment measured recovery of the writing inputs. Complete definition meaning requires separate scoring of the writer’s own answer. [Independent assessment](../../references/derivative_head_assessment_result.md)

## A FIT example

![Original headword, starkly](examples/starkly/head.png)

*Starkly* is the first row in the released definition training set. The program proposed `stark`, `st-` and `-ly`. Adding the suffix reproduces the head exactly. Adding the prefix gives `ststark`, four character edits away. The selected base’s first indexed sense is Princeton WordNet adjective 00556881. All four rows reproduce the training page byte for byte. The nearest control retrieved `star` and chose the same suffix. Its page therefore carries the astronomical noun sense 09444100. This single training example checks the interface. [Program page](examples/starkly/program.png) · [Nearest page](examples/starkly/nearest.png) · [Original-image and CLI replay](../../references/evidence/derivative_head_frontend/replay.json)

## Program and nearest controls

Each visible input cell is 16 by 24 pixels in the primary grayscale atlas. A head may contain 1–32 visible cells. `crop_head(page_png)` removes the other three rows and right-hand white padding from a native four-field PNG. The reader requires an exact optical match and reports unsupported inputs with `ValueError`. The packaged 32-pixel atlas reproduces all 95 original printable ASCII bitmaps used to bridge the two readers.

`Reader.load().predict(head_png, arm="program")` returns the three raw readings, the SHA-256 of every raw output tile, both reconstruction distances, the literal boundary matches and the selected fields. An output outside the ASCII atlas retains its tile hashes and has a null text reading. The base must be lowercase and differ from the head. The smaller character-edit distance chooses the affix. A literal prefix or suffix breaks a distance tie if only one candidate matches its boundary. An unresolved tie leaves the affix unset. The record retains individually resolved fields when the joint decision abstains. [Runtime](../../ilm/derivative_head_reader.py)

`read_base_sense(word)` looks up only the predicted base’s first indexed synset, in noun, verb, adjective, adverb priority order. It returns the wording and its part of speech, index rank and byte offset. An unavailable or unrenderable first sense leaves the page unavailable. Predicting a base and affix itself makes no dictionary query.

## Runtime and source credit

All four head readers execute on CPU. The joint and literal paths use Python, Pillow, NumPy and the published joint rules. The earlier program and nearest paths additionally use RapidFuzz and import the original visual-model package with its Torch dependencies. The original authenticated 424,748-byte checkpoint includes book-derived forms and is kept on the training workstation. `--weights PATH` accepts the same weights with their sibling `fit.json`. Page construction uses the original Princeton WordNet archive at `data/raw/visual_action_semantics/wordnet.zip`. The example’s affix relation comes from the Wiktionary extraction, row 314806, etymology 1. [Data and attribution](../../references/affix_definition_data_result.md) · [WordNet license](../../references/evidence/affix_definition_data/WORDNET-LICENSE.txt)

On one pinned CPU, fresh CLI processes took 3.07 s for the program and 2.45 s for nearest, including model restore, WordNet lookup and file output. Peak process RSS was 733 and 738 MiB. Seven warm calls on *starkly* had median head-analysis times of 0.23 ms and 1.07 ms respectively. These timings describe this word and machine. [Measurement receipt](../../references/evidence/derivative_head_frontend/replay.json)
