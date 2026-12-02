# Visual clause splitter

The model learns local changes that turn one pictured English sentence into two. Both arms preserve the source prefix and suffix. The literal arm inserts learned word images. The referent arm can also fill one slot in the second sentence with earlier ink from the current input.

```python
from PIL import Image
from ilm.visual_lm.clause_split import ClauseSplitter

model = ClauseSplitter("models/visual_clause_split", "referent")
with Image.open("sentence.png") as page:
    sentences, decision = model.answer(page)
```

Use `"literal"` for the matched literal-only arm. The input follows the repository's aligned 32-pixel glyph-cell layout, with blank cells separating words. Each returned sentence is a list of original-format word-image byte strings. Two lists indicate a split. On abstention the single list contains the input runs. The API reads image pixels directly, including the content of any source-bound copy.

The decision is JSON-serializable. It always includes `arm`, `split`, and `source_words`. A split adds the zero-based source `splice`, number of source words `consumed`, operation digest, family `support` and `denominator`. For a source-bound result, `copy_span` is a half-open source word interval and `copy_target` is its zero-based insertion index in the second returned sentence. Both fields are null for a literal insertion. Abstentions include a `reason`.

The shared `operations.zip` stores admitted operations, support counts and literal output ink. Source patterns use SHA-256 hashes of the actual word bitmaps. The referent arm includes all literal operations. Selection and tie-breaking are specified in the frozen ranking. [Operational specification](../../references/visual_clause_split_ranking.md) · [Training receipt](../../references/evidence/visual_clause_split/fit.json)

The training data come from Wikipedia contributors via WikiSplit, compiled by Jan A. Botha, Manaal Faruqui, John Alex, Jason Baldridge and Dipanjan Das. The learned operations and derived word-image assets are distributed under CC BY-SA 4.0. The training program aligns the released human revisions and aggregates distinct-source support. [Pinned WikiSplit release](https://github.com/google-research-datasets/wiki-split/tree/80f5bddf42d1a68201b7b107ee4b8d86d82e9fde) · [Dataset paper](https://arxiv.org/abs/1808.09468) · [License](https://creativecommons.org/licenses/by-sa/4.0/)

To reproduce the fit, place the pinned `train.tsv.zip` and `tune.tsv` in `data/wiki_split_source/` in a fresh checkout with the project's renderer and fonts installed. Run `PYTHONDONTWRITEBYTECODE=1 python3 -B -m scripts.fit_visual_clause_split`. The training row ledger, optical vote counts, raster round trips and changed-source probe are stored under `artifacts/visual_clause_split/training/`.

For a native input PNG, run `python3 -m scripts.split_pictured_sentence --input sentence.png --output revision.png` from the repository root. The saved PNG preserves every emitted glyph cell and places a blank line between sentence groups. The 24 assessed input pages and revisions are available in the [original PNG archive](../../publication/ilm-nature/evidence/clause_split_reviewed_pages.zip). [Held results](../../references/visual_clause_split_result.md)
