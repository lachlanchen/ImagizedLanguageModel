# Two-sentence visual writer

This fitted English revision model reads one sentence as a row or wrapped lines of 32-pixel glyph cells. A blank cell separates words. It emits two sentences as a PNG. The writer learns where to break the source, where to resume, and which earlier word images to copy to open the second sentence. Only the full stop comes from its stored writing repertoire.

From the repository root, run the following command with an unused output path.

```sh
python -m scripts.write_visual_clause_splice \
  models/visual_clause_splice/examples/band_source.png /tmp/ilm-band-output.png
```

The command loads the released scikit-learn 1.7.2 pickle. Add `--no-copy` to retain the two predicted boundaries and remove the copied opening. Input requires the project's aligned page format. General scanned pages and conversational prompts are outside this writer's training task.

The CLI reproduced the [band output](examples/band_output.png) byte for byte. It wrote “The left” where the source required “The band left”. On 32 held revisions the independent masked model reviews credited one grammatically complete, faithful answer. The earlier Wikipedia-trained editor earned eleven. This writer is available for comparison. [Fit, comparisons and limitations](../../references/visual_clause_splice_result.md)

The included pages show the earliest [gain](examples/first_gain_output.png) against the copy-disabled writer and the earliest [loss](examples/first_loss_output.png) against the earlier Wikipedia-trained writer. Wikipedia contributors supplied the original text. WikiSplit examples are adapted under CC BY-SA 4.0 and the DiscoFuse band example under CC BY-SA 3.0. The generated examples are distributed with their respective source terms. [WikiSplit source](https://github.com/google-research-datasets/wiki-split) · [DiscoFuse source](https://github.com/google-research-datasets/discofuse)
