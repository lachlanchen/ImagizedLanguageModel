# Write an origin from a pictured dictionary entry

The repeated-read model takes a pictured question and a grid of pictured facts and writes a reply as a PNG. On the included *infundibulo-* entry it wrote **From Latin infundibulum.** The checkpoint contains the full learned model and literal printer bank. Inference runs on CPU without an OCR engine, tokenizer, external model or network call. [Input page](examples/first-exact/page.png) · [Pictured question](examples/first-exact/question.png) · [Actual reply](examples/first-exact/actual.png)

```bash
example=models/pictured_origin_prose/examples/first-exact
python -m scripts.write_pictured_origin_prose --page "$example/page.png" \
  --question "$example/question.png" --output reply.png
cmp reply.png "$example/actual.png"
```

For a typed question, use `--question-text 'Explain its etymology.'`. This option renders the prompt before inference and requires the project training typeface. The image-only path takes a strip of 32 × 32 cells and a page in the [row-aligned lexical layout](../lexical_clause/README.md). The page heading is display metadata. Each of the following rows gives a pictured key and value. Training used earlier form, source language, relationship and an optional gloss. Raw full-page segmentation remains separate. Pass `--weights models/pictured_origin_prose/once.safetensors` to run the matched one-row writer.

**What to expect.** On 237/240 held families, the repeated-read writer returned both source values and stopped across all four page versions. It reproduced 17/240 original source sentences exactly. On the first entry it gave the right earlier form and language, then invented a reading. Reworded requests for a single field also often produced an entire origin instead. [Actual failure](examples/first/actual.png) · [Full evaluation and limitations](../../references/pictured_origin_prose_result.md)

The references and structured ancestry are from English Wiktionary, distributed under CC BY-SA 4.0. Each example's page heading identifies its dictionary entry, including the separate Japanese-origin sense of *shaken*. [Dataset card and licences](../../datasets/ilm_etym/README.md)

For a fresh fit from the repository root, install the project's Python dependencies and use an unused directory. The study used one RTX 4090 D. The canonical evaluation panel in the repository identifies the 240 published held headwords.

```bash
export ILM_ORIGIN_PROSE_DIR="$PWD/artifacts/origin-prose-reproduction"
python -m scripts.prepare_pictured_origin_prose
cp references/evidence/pictured_origin_prose_v1/panel.json "$ILM_ORIGIN_PROSE_DIR/results/"
CUDA_VISIBLE_DEVICES=0 python -m scripts.train_pictured_origin_prose
python -m scripts.evaluate_pictured_origin_prose
python -m scripts.audit_pictured_origin_prose
python -m scripts.audit_origin_evidence_content
```
