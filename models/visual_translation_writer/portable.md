# Running the visual translator offline

The free writer accepts one Chinese sentence as a grayscale PNG, 32 pixels high and one 32-pixel cell per glyph. Its four model files total 29,160,915 bytes. Inference uses the learned source encoder, the English glyph decoder and the stored glyph images. The optional translation memory adds 95,894,905 bytes for the pictured training sequences and their stored English vectors.

From a checkout with the Git LFS model files present and the project’s Python dependencies installed, this command writes a native answer image on CPU.

```sh
python -m scripts.write_visual_translation \
  --source models/visual_translation_writer/examples/yan/utterance/source.png \
  --mode free --output answer.png --trace answer.json
```

For typed Chinese, the following command draws the input with Noto Sans CJK TC before encoding. The English readback comes from the actual output cells. Shared letter shapes are recorded in the JSON.

```sh
python -m scripts.translate_visual_text '他一言不發，默默離開了會場。' \
  --mode hybrid --input-png source.png --output answer.png --readback answer.json
```

A Linux replay used an isolated network namespace and device tree with the Python runtime, system libraries, system fonts and the explicitly listed inference modules and weights. The two pictured free requests had access to the four model files. The two typed requests also mounted the retrieval arrays and readback table. All four reproduced the published PNG bytes and EOS decisions, and both typed inputs reproduced the original source strips. This establishes offline execution on the tested machine. On the separate 32-source assessment neither reader credited a complete free or hybrid translation. [File sizes, hashes and four comparisons](../../references/evidence/visual_translation_audit/deployment.json) · [Replay code](../../scripts/verify_translation_cpu_bundle.py) · [Meaning assessment](../../references/visual_sentence_translation_assessment_result.md)
