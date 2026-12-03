# Generating a pictured Shuowen commentary

The writer takes a single rendered *Shuowen Jiezi* lemma and emits a commentary one glyph at a time. Its global counts came from 9,710 authentic training notes. The conditional writer also consults note counts from up to eight optically similar training lemmata. It starts with an empty history and writes until EOS wins or it has emitted 256 glyphs. The fitted glyph inventory and starting, continuation and stopping counts are in the checkpoint. [Training receipt](fit.json) · [Registered experiment](../../references/duan_glyph_writer_protocol.md)

Run this from the repository root with a black-on-white grayscale lemma PNG laid out in contiguous 32 × 32 cells. Use the same Noto Sans CJK TC rendering as the published images. The command prints the stopping reason and number of emitted glyphs.

```sh
python3 -m scripts.write_duan_glyph --lemma lemma.png --output commentary.png
```

For a runnable example, the reserved 言 entry has two pictured clauses. The writer supplied a pronunciation formula for the second clause, but its spelling and rhyme division both differed from Duan’s. The demonstration includes the source, original output, authentic note and byte-for-byte replay command. [Both 言 examples](examples/yan.md)

The default state is the released Python pickle in this directory (SHA-256 `6bb9ffda786b6e4a22313d976f4d2b34b1b93b6fc30331262a92303f64006a7c`). Load a pickle only from a trusted source. Pass `--global-only` to run the corpus model alone. For the exchange control, pass another pictured lemma using the default conditional writer. In the evaluation this was the next distinct clause in cyclic order within the same entry.

On 1,000 held note links, the conditional writer used 66.158 bits per event, the corpus writer used 65.414 and the exchanged-lemma writer used 66.763. Each writer reproduced zero complete authentic commentaries among 999 clauses with a retained reference. The outputs come from a historical transcription through one modern font. In a separate masked reading of 24 held lemmata, one model reviewer credited five conditioned answers with at least one supported explanation. Three of those five also contained an unsupported pronunciation spelling. Two earned support, readability and completeness with no flagged unsupported assertion. Four sampled lemmata lacked a retained note. The reviewer had prepared the pictured corpus. [Evaluation and original PNGs](../../references/duan_glyph_writer_result.md) · [Dataset attribution and licence](../../datasets/ilm_etym/README.md)

## Writing glyphs pictured in the prompt

An optional source pointer uses this checkpoint and the fitted spatial ink law. It can emit a previously unseen glyph directly from the supplied lemma. Starting in the repository root, the following command runs the released writer on a grayscale input and saves its actual output.

```sh
python3 -m scripts.write_duan_visible --lemma models/duan_glyph_writer/examples/visible-mu/lemma.png --output /tmp/visible-mu.png
cmp /tmp/visible-mu.png models/duan_glyph_writer/examples/visible-mu/answer.png
```

For the [pictured 蒮 clause](examples/visible-mu/lemma.png), the [actual reply](examples/visible-mu/answer.png) reads 。隺聲。 The central 隺 was absent from the training answers. With the pointer, the model wrote 46 previously unseen forms on the assessed corpus. It reached the length limit on 315 of 1,157 clauses and matched zero whole notes. [Paired evaluation and source pixels](../../references/duan_visible_glyph_result.md)
