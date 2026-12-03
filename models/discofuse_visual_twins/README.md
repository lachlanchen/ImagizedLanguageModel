# A visual writer trained on one million Wikipedia revision families

This 510,898-parameter recurrent writer reads an aligned page of word images and emits a two-clause answer image. At a writing step it can point to source ink, use the learned distribution over a bank of 3,428 word images, apply supported edits, insert a clause break or stop. It can carry unfamiliar source ink into its output. The two directories contain the terminal checkpoints for the matched experiment. The ordinary arm saw each original twice. The paired arm saw the original and a corresponding change to both the source and its revision. Each arm trained on one RTX 4090 D for 62,500 optimizer steps. [Architecture](../../ilm/visual_lm/discofuse_writer.py) · [Protocol](../../references/discofuse_paired_writer_protocol.md)

Run the paired writer on an original held page. CPU inference uses the bundled checkpoint, motor bank and training receipt. The source PNG uses aligned 32-pixel glyph cells with blank cells between word runs.

```bash
python -m scripts.evaluate_discourse_twins write --arm paired --device cpu \
  --work models/discofuse_visual_twins \
  --page references/evidence/discofuse_paired_writer/terminal/examples/gain/0-source.png \
  --output /tmp/ilm-discourse-answer.png
```

The released command reproduced every pixel of the saved answer on this example. Changing `--arm` to `ordinary` restores the control. Each exported checkpoint is bound to its motor bank by SHA-256. The 1,024 held families include a source and its partner. Both answers matched the corpus-rendered references on 489 families for paired training and 463 for ordinary training. Independent factual explanation, answering arbitrary questions and whole-system efficiency require separate comparisons. [Results](../../references/discofuse_terminal_writer_result.md) · [Full held-image index](../../references/evidence/discofuse_paired_writer/terminal/held-index.json)

The Wiki­pedia source text was compiled into DiscoFuse by Geva and colleagues. The released input images, edited inputs, reference images and machine-generated revisions are attributed to Wikipedia contributors under CC BY-SA 3.0. [DiscoFuse](https://github.com/google-research-datasets/discofuse) · [License](https://creativecommons.org/licenses/by-sa/3.0/)
