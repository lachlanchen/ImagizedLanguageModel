# Optical glyph-field reader

This English print model predicts an image continuation from a pictured or typed book passage. It emits fixed 32 × 32 bitmap shapes, plus a paragraph-stop decision, using local suffix statistics and a learned correction from the preceding ink. The long correction uses up to 256 pictured cells. The same architecture with five cells provides a matched control. [Performance, limitations and original outputs](../../references/optical_field_result.md)

From the repository root, run either command on CPU with NumPy, SciPy, Pillow, fontTools, safetensors, PyTorch and the training face (Noto Sans CJK regular) installed.

```bash
python -m scripts.write_optical_field --text "When the rain stopped, " --temperature 1 --seed 6101 --output answer.png
python -m scripts.write_optical_field --image prompt.png --cells 256 --limit 80 --output greedy.png
```

Image input uses row-major aligned print cells. Use the pictured pilcrow (¶) to indicate a paragraph boundary within a grid. Typed input accepts a newline in the same position. Set `--cells` to the occupied length when the final input row has padding. The default is greedy output. A positive temperature samples the distribution; a fixed seed reproduces the sample. An empty image with a reported stop means the model predicted an immediate paragraph end. The output repertoire covers printable ASCII in this font. Unknown input bitmaps are rejected.

## What to load

| Arm | Files besides the shared ink inventory | Function |
|---|---|---|
| `long` | `counts.npz`, `long.safetensors` | Correction using 256 previous cells |
| `short` | `counts.npz`, `short.safetensors` | Correction using five previous cells |
| `counts` | `counts.npz` | Local probabilities estimated on 64 books |
| `all_counts` | `all_counts.npz` | Local probabilities estimated on all 96 books |

The shared print inventory is in `ink.npy`. Compressed file sizes and hashes are recorded in the fit receipt. Loading expands the sparse counts into a floating-point probability table. The supplied font renders typed input and the paragraph marker. Pixel inference uses the stored shape inventory. [Fit receipt](../../references/evidence/optical_field_v1/fit.json)

## Reproduce

The preparation script restores the pinned public-domain book sources and compares reconstructed splits against the release manifest. Run the commands from the repository root. Preparation also needs requests and the existing book-study dependencies.

```bash
python -m scripts.prepare_optical_field
python -m scripts.replay_optical_field
python -m scripts.recount_optical_field
```

For an independent full fit and evaluation, use a separate checkout. Set aside the released `fit.json`, `results.json` and `decoding.json` from `references/evidence/optical_field_v1/`, and both `optical_field_outputs.zip` and `optical_field_samples.zip` from `publication/ilm-nature/evidence/` in that checkout. Preserve the book manifest. Then run the following after preparation.

```bash
scripts/with_ilm_gpu python -m scripts.train_optical_field
scripts/with_ilm_gpu python -m scripts.evaluate_optical_field
scripts/with_ilm_gpu python -m scripts.audit_optical_field_output
python -m scripts.recount_optical_field
python -m scripts.replay_optical_field
```
