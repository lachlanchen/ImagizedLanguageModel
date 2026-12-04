# Define a derivative from its spelling and base meaning

Give the writer four fields in order, either typed or as one grayscale PNG. The derivative and its base occupy the first two rows. The third row supplies the position-marked affix (for example, `re-` or `-ness`), and the last row supplies the dictionary definition of the base. There is no derivative definition among the inputs. The public CLI writes the source, the effective model input, the answer PNG and a JSON trace to the output directory.

For an existing image in the primary DejaVu Sans Mono face, run this command from the repository root.

```bash
python -m scripts.define_derivative --image source.png --mode edit --out-dir /tmp/definition-edit
```

Use `--mode masked` for the four-pass neural writer, `--mode edit` for the fit-selected definition template, or `--mode nearest` for the unchanged nearest FIT definition. The compact non-neural writers require NumPy, SciPy and Pillow. The masked writer also requires PyTorch and safetensors. Each uses its released checkpoint. With `--model DIRECTORY` you can choose a local checkpoint for that mode. [Count and transfer registration](../references/derivational_definition_baseline_protocol.md) · [Masked writer registration](../references/derivative_mask_writer_protocol.md)

For a typed request, the CLI first draws the same four-row image. This example shows how to check the input without loading a model.

```bash
python -m scripts.define_derivative \
  --head reuse --base use --affix re- --base-gloss 'put to use' \
  --face alternate --known-face alternate --plan-only --out-dir /tmp/definition-input
```

For a suffix, attach the leading hyphen to the argument, as in `--affix=-ness`. The primary and alternate faces are DejaVu Sans Mono and Liberation Serif at the codec's fixed size. For an existing page drawn by the alternate renderer, `--image source.png --known-face alternate` checks the exact font cells and converts them to the primary grid. Without a declared input face the writer uses the original primary optical reader directly. A photographed page or a different font rasterization can fail the exact check. The input audit measured how much this matters. [Font measurements and original images](../references/derivative_source_font_result.md)

The files are `source.png` (the supplied or rendered source), `effective.png` (the exact model input), `answer.png` and `trace.json`. A plan-only call writes the first two images and the optical readback. A generation trace adds the answer text read from the actual answer PNG, its digest and the writer's complete record. Masked length counts words and preserves an absent EOS. Edit and nearest report printed character cells. A reused or circular definition can be well formed and still fail to explain the derivative. [CLI implementation](../scripts/define_derivative.py)
