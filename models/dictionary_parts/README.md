# Read a printed dictionary part

The classifier reads an image of an English headword or a Chinese character. It writes the recorded English suffix or the Chinese phonetic component as a grayscale image. The task is supplied. Answers come from 212 English and 220 Chinese forms. A separate English sequence reader accepts proportional word crops. All inference weights are local. [Raw output and held performance](../../references/dictionary_parts_result.md) · [Data and licences](../../datasets/ilm_etym/pictured_parts/)

Run from the repository root with PyTorch, NumPy, Pillow, fontTools, OpenCV and safetensors. Typed input uses the Noto CJK fonts; proportional scan inference reads the supplied image and stored shape inventory.

```bash
python -m scripts.write_dictionary_part --task zh --text 佺 --arm two_faces --output part.png
python -m scripts.write_dictionary_part --task en --image headword.png --scan --output suffix.png
python -m scripts.write_dictionary_part --task en --text abductional --output suffix.png
```

For an aligned image, supply a black-on-white print strip 32 pixels high and at most 144 pixels wide. A proportional English scan can be any size. Crop one headword, excluding the definition and neighboring lines. The scan front end predicts an ordered stream of 26 canonical letter shapes plus CTC blank. The classifier consumes their reassembled image and selects a stored answer bitmap. An answer can be wrong even when the optical reading is exact.

| Weights | Training |
|---|---|
| `supervised.safetensors` | Original print face only |
| `book_warm.safetensors` | Masked book-image reconstruction followed by the same supervised schedule |
| `one_face.safetensors` | Eight more epochs from book initialization in the original face |
| `two_faces.safetensors` | Matched eight epochs with additional training typefaces |
| `scan_front.safetensors` | English proportional-print sequence reader, paired by default with the two-face classifier |

The classifier has 753,536 parameters and the English scan front end adds 197,115. The shared answer inventory resides in `answers.npy`, with its labels in `labels.json`. The letter bank for scan inference resides in `scan_letters.npy`. Header characters, part selection and glyph shapes have separate sources of error. Whole-page parsing, historical drawing and free explanations are outside this interface.

### Reproduce training

Use a fresh checkout or separate output tree and set aside the frozen result files, model directory and the two answer archives in that checkout. Build the private shelf and public splits first. Run the commands below in order. Replaying the finished models only requires the weights and the appropriate input images. The final scan verification uses the private held crops.

```bash
scripts/with_ilm_gpu python -m scripts.train_dictionary_parts
python -m scripts.evaluate_dictionary_parts
scripts/with_ilm_gpu python -m scripts.adapt_dictionary_typefaces
python -m scripts.etym.scan_part_transfer
python -m scripts.etym.prepare_scan_words
scripts/with_ilm_gpu python -m scripts.train_scan_word_reader
python -m scripts.verify_scan_word_reader
```
