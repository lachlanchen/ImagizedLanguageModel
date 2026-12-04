# Write a definition on a word canvas

Give the writer an English derivative, base, affix and base definition as a four-row native image. It predicts a word count and fills one blank at a time, using words that are already visible on either side. The command below runs the fitted model on the first released development page and saves the final answer and all intermediate images.

```sh
python -m scripts.define_with_canvas references/evidence/masked_count_definition_cli/dev/source.png \
  --input page --mode infill --steps --out-dir canvas-reading
```

Read `answer.png` for the model's reply. The JSON records the chosen width, word probabilities, zero-based commitment order and stopping status. A filled canvas returns `length_complete`. The intermediate PNGs use the words' eventual printed widths for display. The model sees word slots and their visible contents during inference. Set `--mode left` to fill the same predicted length from the left. [Verified original example](../../references/evidence/masked_count_definition_cli/dev/infill/answer.png) · [CLI](../../scripts/define_with_canvas.py)

For a cropped headword from a printed English dictionary, use `--input scan`. This loads the learned print reader, predicts the spelling, base and signed affix, and looks up the base's first indexed WordNet sense. For a single headword strip in the primary project font, use `--input head`. A successful analysis writes the reconstructed four-row `page.png`; when the clue cannot be recovered, the command records the reason and returns an empty image with an abstention. The writer alone needs NumPy, Pillow and the primary font. The scan reader also loads PyTorch and OpenCV. [Three original book replays and one abstention](../../references/evidence/masked_count_printed/README.md) · [WordNet notice](../../references/evidence/full_definition_count_cli/WORDNET-LICENSE.txt)

To draw words from the fitted probability distribution, use the sampler with a fixed seed. On the first training request, *starkly*, seed zero produced “by suppuration stark implacable manner”. The sampled path and an independent evaluation of the completed answer each gave 35.531 bits. This incoherent draw illustrates the difference between a probability calculation and the linguistic quality of a sample. [Saved sample and exact trace](examples/seed0/answer.json) · [Sampling command](../../scripts/sample_count_canvas.py)

```sh
python -m scripts.sample_count_canvas models/pictured_head_analysis/examples/proportional/page.png \
  --seed 0 --out-dir canvas-sample
```

The compressed model learned from 13,018 pictured definitions. On 44 independently verified new families, two masked readers credited 11 whole adaptive replies and 12 left-to-right replies. The earlier autoregressive writer earned 16 or 17. An optional spelling distribution gives previously unseen words finite probability and reproduced all 96 original canvas replies. [Scores, examples and measured costs](../../references/masked_count_definition_result.md) · [Open spelling model](../open_count_canvas/README.md)
