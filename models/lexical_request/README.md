# A visual reader for reworded lexical questions

The two checkpoints encode questions and field names from their glyph images. Given a page with labelled rows, the reader returns the selected row's original pixels. It shares the optical features of the five-book language checkpoint. The separate free writer is available in the [word graph release](../word_graph/). Each new checkpoint has 267,265 parameters. The shared CLI also loads the earlier 381,682-parameter dictionary checkpoint and the 197,568-parameter graph checkpoint. The new selector uses the dictionary checkpoint’s optical stem and its own request encoder. [Measurements and data limits](../../references/lexical_request_transfer_result.md)

From the repository root, ask two pictured questions about *infestuous*. These commands run on CPU without the private book export.

```sh
python -m scripts.write_word_graph --card models/lexical_request/example/card.json --question-png models/lexical_request/example/q0.png --request-reader paired-visual --output /tmp/ancestor.png
python -m scripts.write_word_graph --card models/lexical_request/example/card.json --question-png models/lexical_request/example/q1.png --request-reader paired-visual --output /tmp/language.png
```

The returned strips read *infestus* and *Latin*. The example contains the actual inputs, both recorded answers and the raw model selections. The input format is one horizontal strip of 32×32 cells per question, key or value. A typed question can be rendered using `--question`. Use `--request-reader direct-visual` for the separately trained comparison. A local book or Hanziyuan entry can be supplied by headword as described in the word graph release. [Input card](example/card.json) · [Public replay archive](../../publication/ilm-nature/evidence/lexical_request_replays.zip)

The two held-out authoring panels were produced by local Qwen3 8B and frozen before fitting. The public English case records derive from Wiktionary via Wiktextract/Kaikki, CC BY-SA 4.0. Private entries and Hanziyuan rasters stay on the workstation. [Source dataset](../../datasets/ilm_etym/README.md) · [Licence](https://creativecommons.org/licenses/by-sa/4.0/)

## Reproducing the comparison

Use the prepared word-graph private corpus and published five-book checkpoint. A new output directory keeps the published models and measurements intact. The author panels are distributed in the repository. The training and inference processes have no dependency on a running local LLM.

```sh
export ILM_LEXICAL_REQUEST_RUN_DIR="$PWD/artifacts/lexical-request-reproduction"
CUDA_VISIBLE_DEVICES=0 scripts/with_ilm_gpu python -m scripts.train_lexical_request
python -m scripts.evaluate_lexical_request
python -m scripts.score_second_author_requests
python -m scripts.measure_lexical_request_order
```
