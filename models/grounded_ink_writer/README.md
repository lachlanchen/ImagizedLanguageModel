# Source-conditioned optical dictionary writer

These two research checkpoints read a pictured English headword, passage and question. Each chooses complete word images or a sequence of individual glyph images, a sentence boundary or a stop. Both have 542,008 parameters. The ordinary checkpoint learns from the answer alone. The witnessed checkpoint also learns which source span supports each sentence. They require the original word atlas in `models/paired_reason_revision/atlas.zip`, PyTorch, safetensors, NumPy and Pillow. The writer itself uses neither a font nor a text transcription at inference.

The two checkpoints gave zero grounded origins on 16 unfamiliar pages. The independently trained passage reader preserved all 16 explanations and remains the default for an actual dictionary query. The example contains the first held source, its hypothetical edit, the optical question, and original reader and witness-trained answers. [Evaluation and figures](../../references/grounded_ink_writer_result.md) · [Example](examples/caine/)

To reproduce the witness-trained answer, run this command from the repository root.

```sh
python3 -m scripts.explain_pictured_origin \
  --page models/grounded_ink_writer/examples/caine/page.png \
  --question models/grounded_ink_writer/examples/caine/question.png \
  --writer witnessed --output /tmp/caine.png
```

Use `--writer reader` for the selected source passage. Inputs use 32×32 grayscale cells and whitespace-delimited word images. The first row of the page is the headword. The writer limits free output to 72 word or layout decisions. It pools identical source/bank words and scores up to eight leading whole-word candidates and three spelling proposals, in which a width-three search extends to 24 glyphs. Its selection thus approximates the most probable surface. A timeout is recorded separately from a learned stop. Wiktionary contributors supplied the original English dictionary prose via Kaikki and Wiktextract, CC BY-SA 4.0. The uncertainty edit is a hypothetical test case. [Data card](../../datasets/ilm_etym/README.md)
