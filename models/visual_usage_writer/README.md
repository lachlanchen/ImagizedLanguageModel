# Write an English definition from pictured Chinese usage

This 3.84-million-parameter encoder–decoder takes two grayscale strips, one for a Chinese headword and one for its use in a sentence or collocation. It can write an English gloss one glyph at a time. It can also score a supplied set of pictured definitions. The two interfaces answer different questions about language learning. [Study design](../../references/visual_usage_writer_protocol.md) · [Two original 言 replies](examples/yan/README.md)

## Held meanings

On 204 development headwords with two distinct usages each, the writer chose both attached definitions for 48 headwords. A trained bilingual lexical baseline also solved 48. Fourteen successful pairs were shared, with 34 gains and 34 losses. When the writer had to supply the wording itself, none of 408 replies matched the attached gloss. A masked model reviewer assessed 48 of the usages before seeing candidate definitions and credited zero complete, supported free answers. The likelihood of a supplied definition moved in the expected direction on average, but the writer still struggled to choose an appropriate opening. All 134 correct first-word matches were “to”. [Independent assessment](../../references/kaikki_example_sense_assessment_result.md) · [First divergence in the native output](../../references/visual_usage_prefix_result.md)

Only 48 queries contained a Chinese example shape absent from training. Permuting the visual features of those new shapes changed four of 408 individual choices and preserved the overall number correct. With the original features two additional headwords had both meanings correct; the interval for mean attached-definition likelihood included zero. [Unfamiliar-shape control](../../references/visual_usage_novel_ink_result.md)

On the fixed 24-head subset, the ILM recovered both meanings for eight heads. A local quantized Qwen3-VL-8B recovered both for three heads through its four-image interface and for 16 from ordinary text. When candidate order was reversed, Qwen recovered both meanings for one head with images and 14 with text. [Matched inputs and order check](../../references/usage_qwen_reference_result.md)

## Run on CPU

From the repository root, use Python with PyTorch, Pillow, NumPy and safetensors. The typed-input helper also uses the corpus renderer and its Noto Sans CJK TC face. To try the trained model immediately, run it on a supplied pair of PNGs.

```sh
python -m scripts.write_visual_usage \
  --head models/visual_usage_writer/examples/yan/speaking/head.png \
  --example models/visual_usage_writer/examples/yan/speaking/example.png \
  --output /tmp/gloss.png --trace /tmp/gloss.json
```

Each input is one row of 32-by-32 pixel cells in 8-bit grayscale, black on white. For typed input, run `python -m scripts.picture_usage_request --headword 言 --example '他直言這個計畫還不成熟。' --directory /tmp/ilm-yan` to produce the two source PNGs. Arbitrary page layout and handwriting require a preceding segmentation step. A source shape absent from training retains its pooled pixel features. Each freely emitted glyph uses the original bitmap for the event chosen by the decoder. The trace records the number of tiles and whether the model emitted its end event or reached the 192-tile limit.

For choice among senses, repeat `--candidate definition.png` for each candidate. In the default selection mode the score of a definition is its mean log probability with the pictured usage, minus its mean log probability with the headword alone. Every candidate score includes the end event. A selected answer reproduces the candidate's original image.

## Training

Training used 36,808 editorially linked headword–usage–definition records and 36,081 available translations from English Wiktionary's Chinese entries. Among them, 1,901 pictured headwords supplied examples attached to at least two distinct definitions. The training schedule alternated definition writing, example translation and within-headword comparisons. It completed 2,400 AdamW updates on one RTX 4090 D. These counts refer to one model trained from scratch. The trained state occupies 15,378,920 bytes plus the ink inventory. [Corpus and attribution](../../references/kaikki_chinese_senses_result.md) · [Training receipt](fit.json)

On 128 fixed training records an independent CPU replay measured 4.971 nats per event at initialization and 1.855 after training. Every one of those definitions received higher mean probability. This measurement supplies the correct preceding output glyphs. Free writing uses the model's own preceding output. [Independent replay and per-example scores](../../references/evidence/visual_usage_training_audit/README.md)

The training entry point is `CUDA_VISIBLE_DEVICES=0 python -m scripts.train_visual_usage`. It uses the verified visual corpus, the registered GPU allocation and a resumable checkpoint. It refuses to overwrite an existing terminal model. The released weights support inference without running the trainer or acquiring the lexical comparator.
