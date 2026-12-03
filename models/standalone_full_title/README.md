# Pictured editor with whole-title alignment

The comparison fit can learn a full-title copy even when the shortest observed edit inserts only part of the title. It used the same 287 individually reviewed training pairs, induction and ranking partitions as the primary fit. The added motor changed candidate sets on 75 of 256 development pages. All 256 answer images were pixel-identical between fits. The ranker selected one exact change on the 166 pages where copying the selected sentence matched no feasible human wording. [Comparison protocol](../../references/standalone_full_title_training_protocol.md) · [Complete paired counts](../../references/evidence/standalone_full_title/alignment_comparison.json)

To replay the frozen comparison model from the repository root, use the primary model's original input image.

```sh
python3 -m ilm.visual_lm.standalone_page \
  --model models/standalone_full_title/editor.joblib \
  --page models/standalone_reviewed_sentence/examples/input.png \
  --output /tmp/ilm-full-title-answer.png
```

The input and output format, data attribution and instructions for preparing a new input are in the [primary model card](../standalone_reviewed_sentence/README.md).
