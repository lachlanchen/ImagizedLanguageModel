# Running the pictured commentary writer on a CPU

The standalone archive runs the evaluated PNG writer with Python, NumPy and Pillow. Place the existing `writer.pkl` alongside it, or supply `--model PATH`. It verifies the published weight digest before loading. Run the following command from the repository root to generate the complete note for 尚.

```sh
python3 -I models/duan_spelling_program/inference.pyz \
  --lemma models/duan_spelling_program/examples/shang/source.png \
  --field models/duan_spelling_program/examples/shang/field.png \
  --output /tmp/shang.png
cmp /tmp/shang.png models/duan_spelling_program/examples/shang/learned.png
```

On a system Python installation with NumPy 1.26.4, Pillow 10.2.0 and no PyTorch, this package reproduced all 1,026 development PNGs byte for byte, including every selected program and copied position. In a separate three-run comparison on one CPU core using the same Python interpreter and previously accessed files, median process-launch-to-PNG time fell from 2.21 s to 0.20 s. Median peak process memory fell from 668 to 74 MiB. These measurements include importing the runtime, loading the checkpoint, writing one answer and exiting. The zipapp can be rebuilt with `python3 -m scripts.package_duan_program --output inference.pyz`. [Runtime and replay receipt](../../references/evidence/duan_spelling_program/portable_replay.json) · [Original example images](examples/README.md)
