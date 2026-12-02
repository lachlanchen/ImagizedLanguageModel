# Pictured word origins and historical forms

This release contains a 381,682-parameter causal dictionary ILM adapted to five LocalKnowledgeTerminal books and two 197,568-parameter relation heads. It accepts horizontal PNG strips of 32×32 cells. The graph reader uses labelled evidence or ranks a supplied set of candidate pictures. The independent causal writer can continue a prefix one output image at a time. The release includes a complete public example with both correct answers and real errors. [Experimental results](../../references/word_graph_result.md) · [Raw free writing](../../publication/ilm-nature/evidence/word_graph_continuations.zip)

From the repository root, return the ancestral form of *abduct* from a pictured card with PyTorch on CPU.

```sh
python -m scripts.write_word_graph --card models/word_graph/example/card.json \
  --question-png models/word_graph/example/q-familiar0.png --output /tmp/ancestor.png
```

The image reads *abductus*. Substitute `q-familiar1.png` to obtain *Latin*, or `q-new0.png` to reproduce the model's incorrect *Latin* answer to a rephrased ancestor question. The default scorer uses the linked neural head. `--request-reader equal` selects the printed-fragment comparator, and `--request-reader combined` selects the fitted blend. Both fragment modes require the published key bitmaps; rendering query strings or canonical keys uses Noto Sans CJK. `--unlabelled` ranks the row targets using only the pictured subject and question. A card names a local subject PNG and a list of key and target PNG paths relative to the JSON. [Example inputs and verified outputs](example/)

On the workstation with the prepared private corpus, retrieve a cached oracle-bone exemplar for 言. The returned image is the actual selected candidate. The site is not contacted.

```sh
python -m scripts.write_word_graph --source hanziyuan --word 言 \
  --question '請寫這個字的甲骨文。' --output /tmp/yan-oracle.png
```

To generate a continuation from the causal model, provide a pictured prefix or use `--prefix` to render a string. The writer uses the earlier published 512-shape alphabet; each emitted shape becomes the next input. The count fixes the output length. The 41-prefix evaluation yielded zero exact 16-cell continuations.

```sh
python -m scripts.write_word_graph_continuation --prefix-png models/word_graph/example/subject.png \
  --count 16 --output /tmp/free.png
```

## Reproducing the fit

A new run needs the owner's checksum-matched LKT export, prepared historical splits and raster cache, and the public English corpus. The release contains the trained weights for inference without private data. Set the output root to keep each fit's evidence separate. The default shelf is `~/Nutstore Files/Share/LLMRAG/ILM`.

```sh
export ILM_WORD_GRAPH_RUN_DIR="$PWD/artifacts/word-graph-independent-run"
python -m scripts.etym.word_graph
scripts/with_ilm_gpu python -m scripts.train_word_graph
python -m scripts.evaluate_word_graph
python -m scripts.train_glyph_request_memory
python -m scripts.audit_word_graph_panels
python -m scripts.measure_graph_proof_conditions
python -m scripts.write_word_graph_continuation --replay
```

The public card and lexical case images are adaptations of English Wiktionary entries via Wiktextract/Kaikki, CC BY-SA 4.0. Their ancestor and language labels describe the extracted records. The private book records and cached Hanziyuan specimens are retained on the owner's workstation. [Source card](../../datasets/ilm_etym/README.md) · [Wiktionary contributors](https://en.wiktionary.org/wiki/abduct) · [Licence](https://creativecommons.org/licenses/by-sa/4.0/)
