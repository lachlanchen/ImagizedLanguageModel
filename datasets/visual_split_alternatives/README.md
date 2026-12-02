# Two pictured answers to the same Wikipedia sentence

The archive contains 2,141 distinct English training sentences. Each has one input image stream and two different proposed splits of that sentence. DiscoFuse produced one split automatically. WikiSplit supplies the alternative from Wikipedia revision history. The original archive includes assessments for 24 families. A companion file extends that coverage to 72. All 2,141 families belong to the training material of the separate million-family neural writer. Use fresh sources to assess learning. [Download the pictured corpus](pictured_alternatives.zip) · [Source row locators and hashes](../../references/evidence/authored_split_quality/candidates.jsonl.gz)

Each line of `rows.jsonl` records a family identifier, a source and two answers named `automatic` and `revision`. A word is an ordered list of indices into the accompanying 85-image palette, `glyphs.npy`. Each tile is a 32 by 32 unsigned-byte ink mask. Each answer is a pair of ordered word lists. `accepted` is null for unreviewed families and lists the options accepted by both masked model reviewers elsewhere. An empty list means neither answer passed. `reachable` records whether the corresponding answer has a complete emission path under the current writer. A different writing model can use its own repertoire.

To consume reviewed pairs with the existing neural writer, run the following from the repository root with its prepared optical index.

```python
from pathlib import Path

from ilm.visual_lm.discourse_actions import WordImages, batch_for
from scripts.prepare_split_preferences import examples
from scripts.train_discourse_twins import DATA

corpus = Path("datasets/visual_split_alternatives/pictured_alternatives.zip")
ink = WordImages(DATA)
for family, preferred, options in examples(corpus, ink, paired_only=True):
    other = next(name for name in options if name != preferred)
    batch = batch_for(ink, [options[preferred], options[other]])
    # writer.sequence_logp(batch) returns the two complete answer scores.
```

In the original 24-family assessment, seven strict preferences have two writable answers. Three further families have a writable preferred answer. One further preference requires words outside the current repertoire. The remaining thirteen reviewed families received the same decision on both alternatives. For provenance and reproduction, the builder verifies both upstream training archives and their row hashes before encoding. Run `python -m scripts.prepare_split_preferences` to rebuild into `artifacts/authored_split_pairs/`. [Review results and limitations](../../references/authored_split_quality_result.md) · [Reproducible writer integration](../../references/evidence/authored_split_quality/writer_integration.json)

Two independent model readers per family have since assessed 48 additional sources from the same fixed hash order. Across all 72, 38 families have exactly one answer accepted by both readers on grammar and meaning, including 20 revised and 18 automatic answers. For 33 of those families the preferred answer is writable, and for 18 both answers are writable. The companion file includes separate votes on both axes for all 144 alternatives and identifies each corresponding assessment. Pass `expanded=True` to `examples` to load the extended preferences. Verify the companion file with `python -m scripts.etym.export_reviewed_split_labels --check`. [Reviewed axes and family IDs](reviewed_axes.jsonl) · [Training judgments](../../references/evidence/reviewed_span_choice/training_frozen.json)

The English sentences are by Wikipedia contributors. DiscoFuse (Geva and colleagues) supplies the Wikipedia source and automatic splits under CC BY-SA 3.0. WikiSplit (Botha and colleagues) supplies the revisions under CC BY-SA 4.0, with third-party material provided as is. The ILM project matched release rows, rendered the text as glyphs and added assessments. This paired adaptation is shared under CC BY-SA 4.0. [DiscoFuse release and attribution](https://github.com/google-research-datasets/discofuse) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) · [WikiSplit release and attribution](https://github.com/google-research-datasets/wiki-split) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
