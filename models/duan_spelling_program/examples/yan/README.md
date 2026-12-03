# What the writer learns from the spelling field for 言

The independent *Shuowen* pronunciation field for 言 supplies two glyphs, 語軒. Duan’s short note reads 語軒切。十四部。 The writer can use those two visible glyphs to recover the spelling. It still has to decide which kind of note to write and which rhyme division to give. [Spelling input](field.png) · [Duan’s short note](../../../duan_commentary/examples/yan-2/note.png)

| Pictured clause | Generated commentary PNG | Reading and comparison |
| --- | --- | --- |
| [直言曰言。論難曰語。](../../../duan_commentary/examples/yan-1/reply.png) | ![語軒切。五部。](clause-1.png) | The writer supplies a pronunciation note where Duan discusses the difference between 言 and 語. [Duan’s explanation](../../../duan_commentary/examples/yan-1/note.png) |
| [从口。䇂聲。](../../../duan_commentary/examples/yan-2/reply.png) | ![語軒切。三部。](clause-2.png) | The spelling agrees with Duan. The generated division 三部 differs from 十四部 in the edition. The earlier writer, given only this clause, wrote 古乎切。十五部。 [Earlier output](../../../duan_glyph_writer/examples/yan-2/comment.png) |

For the second clause, keeping the selected program fixed and replacing the two input glyphs with 於悉 from the entry for 一 changes the answer to 於悉切。三部。 The first two output glyphs changed and the remaining five were identical. This intervention shows which part of this answer the program copies. [Replacement field](field-of-yi.png) · [Actual output with that field](clause-2-swapped.png)

Run either clause from the repository root. The headword selects the dictionary entry, and the model receives the lemma and spelling as PNGs. Both 言 examples were reserved demonstrations outside the development comparison.

```sh
python3 -m scripts.write_shuowen_note --headword 言 --clause 2 --output /tmp/yan.png
cmp /tmp/yan.png models/duan_spelling_program/examples/yan/clause-2.png
```

The raw interface accepts a black-on-white lemma image and a two-glyph spelling image. It reproduces the same output.

```sh
python3 -m scripts.write_duan_program \
  --lemma models/duan_commentary/examples/yan-2/reply.png \
  --field models/duan_spelling_program/examples/yan/field.png \
  --output /tmp/yan-from-pixels.png
cmp /tmp/yan-from-pixels.png models/duan_spelling_program/examples/yan/clause-2.png
```

The edition texts are public domain. The source data and typeface are identified in the corpus card. [Attribution](../../../../datasets/ilm_etym/README.md)
