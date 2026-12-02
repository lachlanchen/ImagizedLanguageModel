# Read a selected historical form from a pictured instruction

Give the local writer a row-aligned source page and a pictured request. The shared reader learns to select each of three historical stages with the same parameters. The writer can copy a visible specimen, print a learned caption and stop. Replay the second half of the illustrated Chinese exchange on 寮 from the repository root.

```sh
python -m scripts.write_character_history \
  --modifier-model models/shared_stage/shared-stage.npz \
  --page models/shared_stage/examples/zh-gain/page.png \
  --question models/shared_stage/examples/zh-gain/question2.png \
  --output /tmp/ilm-shared-stage-reply
```

The request asks for bronze. This page has no bronze specimen and the answer image reports that absence. The first request in the same directory yields the actual oracle form. The canonical comparison uses `models/shared_stage/canonical-stage.npz`. The standard CLI defaults to the calibrated fragment system. Inputs need the supported print and cell alignment. The new scorer missed two of four fresh Chinese requests for every stage plus the meaning. [Measured behaviour](../../references/shared_stage_reader_result.md) · [Source page, both questions and raw answers](examples/zh-gain/)
