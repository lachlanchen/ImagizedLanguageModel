# Lossless model for printed glyph images

This 22,539-byte model codes the grayscale intensities of a 32 × 32 glyph. At each pixel it uses the ink immediately to the left, above and diagonally above-left. The training data are the frequencies of glyph images in 9,710 authentic classical Chinese commentary notes. The coder accepts any 32 × 32 grayscale tile, including a shape absent from the training samples and the font tables. The command-line image convention is black ink on white. [Training and evaluation](../../references/duan_spatial_ink_result.md)

Run from the repository root with NumPy and Pillow installed.

```sh
python3 -m scripts.duan_ink encode glyph.png glyph.bin
python3 -m scripts.duan_ink decode glyph.bin restored.png
python3 -m scripts.verify_duan_spatial_ink
```

The first two commands preserve every pixel intensity. PNG file metadata and container bytes may differ. Each encoded file contains one raw arithmetic frame; the decoder also needs the fitted table in this directory. The verifier decodes every unfamiliar test form in the released frame archive, checks its digest and independently recomputes the raw physical code length from scalar pixel contexts. [Per-form lengths and addresses](../../references/evidence/duan_spatial_ink/tiles.jsonl.gz) · [Source attribution](../../datasets/ilm_etym/README.md)
