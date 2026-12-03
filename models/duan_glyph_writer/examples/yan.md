# Writing a commentary on 言

These are the autonomous writer’s original PNGs for both clauses of the reserved 言 entry. The writer receives one clause as an image. Starting from an empty answer, it chooses each next glyph and decides when to stop. The edition’s notes were used to assess the answers afterwards. Both examples are outside the test scores.

| Pictured clause | Actual model output | Comparison with Duan’s note |
| --- | --- | --- |
| [直言曰言。論難曰語。](../../duan_commentary/examples/yan-1/reply.png) | ![謂公羊。](yan-1/comment.png) | Duan discusses the distinction between 言 and 語. The writer introduces 公羊, which has no support in the note. [Edition’s note](../../duan_commentary/examples/yan-1/note.png) |
| [从口。䇂聲。](../../duan_commentary/examples/yan-2/reply.png) | ![古乎切。十五部。](yan-2/comment.png) | The writer produces the conventional form of a pronunciation note. Both the spelling 古乎切 and the rhyme division 十五部 disagree with the edition’s 語軒切。十四部。 [Edition’s note](../../duan_commentary/examples/yan-2/note.png) |

The writer emitted its learned stop after four and eight visible glyphs, respectively. In each case, restoring the fitted model reproduced the archived PNG byte for byte. Run this from the repository root for the second clause.

```sh
python3 -m scripts.write_duan_glyph \
  --lemma models/duan_commentary/examples/yan-2/reply.png \
  --output /tmp/yan-comment.png
cmp /tmp/yan-comment.png models/duan_glyph_writer/examples/yan-2/comment.png
```

The clause images are quotations from the public-domain *Shuowen Jiezi*, drawn from the CJKVI digital edition and rendered in Noto Sans CJK TC. [Dataset and attribution](../../../datasets/ilm_etym/README.md)
