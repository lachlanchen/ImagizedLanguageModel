# Answer a pictured etymology question

Supply a pictured lexical entry and a pictured question. The model returns a one-fact sentence as an image and chooses when to stop. For example, the included *infestuous* page shows the donor language and earlier word. The two question images ask for different facts. The returned sentences contain *infestus* and *Latin*, respectively. [Source page](examples/fresh-direct-1/page.png) · [Earlier-form reply](examples/fresh-direct-1/actual0.png) · [Language reply](examples/fresh-direct-1/actual1.png) · [Wrong answer to a competing request](examples/fresh-scope-0/actual1.png)

From the repository root with PyTorch, Pillow, NumPy and safetensors installed, run

```bash
example=models/lexical_clause/examples/fresh-direct-1
python -m scripts.write_lexical_clause --page "$example/page.png" \
  --question "$example/q0.png" --output reply.png
cmp reply.png "$example/actual0.png"
```

The page is a grayscale grid of 32 × 32 cells with dark ink on white. Its first row holds the headword. Each following row has a key in its first 20 cells and a value starting in cell 21. Right-hand white padding denotes unused cells. A question is one horizontal strip of the same cells. The helper `pack_page` in the CLI module lays out a page from cell arrays. The interface expects segmented print. All inference weights, the optical front end and the physical printer bank are in the checkpoint. It runs offline on CPU with no OCR, text teacher or font at inference.

The localized weights learned to identify a requested field and write its answer in one editorial sentence form per relation. The matched checkpoint uses the same architecture without the span supervision. For 240 entries, a question asking for two independently varied facts produced zero replies containing both facts across 960 pages. The model is useful for individual source fields. It needs a writer with access to more than one field for a full origin explanation. [Evaluation and source attribution](../../references/lexical_clause_writer_result.md) · [Source data and licences](../../datasets/ilm_etym/README.md)

Reproduce the registered fits and scoring on a workstation with the original graph corpus, earlier fit and frozen lexical-question panels restored, using an unused output directory.

```bash
export ILM_CLAUSE_DIR="$PWD/artifacts/lexical-clause-reproduction"
CUDA_VISIBLE_DEVICES=0 python -m scripts.train_lexical_clause
python -m scripts.evaluate_lexical_clause
python -m scripts.audit_lexical_clause
```
