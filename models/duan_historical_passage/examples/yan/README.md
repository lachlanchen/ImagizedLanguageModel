# Two pictured clauses for 言

The two demonstration clauses for 言 ask different things of a historical commentary. The first distinguishes direct speech from discussion. The second identifies 口 and the phonetic component 䇂. Both receive the same pictured *Kangxi zidian* entry. The frozen passage writer returned complete lines from that entry. The following PNGs are its original outputs. 言 was reserved outside training and the 128-family evaluation. [Pictured source page](page.png) · [Edition addresses and omitted lines](witness.json)

| Pictured *Shuowen* clause | Generated reply | What the reply supplies |
| --- | --- | --- |
| [直言曰言。論難曰語。](../../../duan_commentary/examples/yan-1/reply.png) | ![First generated reply](answer-1.png) | The entry’s sense 辭章, with quotations about speech and formal commitments. It leaves the contrast between 言 and 語 unexplained. |
| [从口。䇂聲。](../../../duan_commentary/examples/yan-2/reply.png) | ![Second generated reply](answer-2.png) | The sense 議 and a quotation from the *Li Sao*. It gives neither the components nor Duan’s pronunciation note. |

The source matters here. Five lines were omitted when the original typeface could not render every glyph in the line. Two omitted lines directly concern these clauses. XML line 2714 quotes the distinction between 言 and 語. Line 2741 gives the components and a variant form. The model could choose among 23 intact lines. The replies address lines 2715 and 2718, respectively. [First output provenance](answer-1.json) · [Second output provenance](answer-2.json)

From the repository root, the first answer can be reproduced with the stored images. The source page can also be rebuilt from the pinned XML using the entry renderer.

```sh
d=models/duan_historical_passage/examples/yan
python3 -m scripts.write_historical_passage --head "$d/head.png" \
  --lemma models/duan_commentary/examples/yan-1/reply.png \
  --page "$d/page.png" --witness "$d/witness.json" --output /tmp/yan-answer.png
cmp /tmp/yan-answer.png "$d/answer-1.png"
python3 -m scripts.picture_kangxi_entry --headword 言 --directory /tmp/kangxi-yan
```

The pictured evidence adapts the 中華開放古籍協會 Open Kangxi transcription of the Tongwen Shuju edition, revision `d64472a760b90088a2d00fb452485340e57ca74b`, under its reported CC BY-SA 3.0 terms. Historical passages are typeset in Noto Sans CJK TC. [Source and licensing](../../../../references/duan_kangxi_evidence_result.md)

## Recovering the missing lines

A second rendering supplied the original codepoints 直, 𠱫, 𡘋, 𤬝 and 𥳑 using the installed HanaMinA and HanaMinB faces. All 23 earlier line images were byte-identical, and all five missing lines became available. The first clause now selected line 2714, which quotes both the contrast between 言 and 語 and earlier writings that discuss it. The writer copied all 228 glyphs of the line. For the second clause the writer returned the same 228 glyphs, although the component explanation appears in the newly available line 2741. The supplied source improved the first answer. The second answer shows a remaining failure to choose a passage appropriate to the question. These two selected clauses provide a diagnostic on one character. [First actual answer](hanazono/answer-1.png) · [Second actual answer](hanazono/answer-2.png) · [Verification and font identities](hanazono/verification.json) · [Prospective comparison](../../../../references/yan_font_coverage_protocol.md)

The additional faces come from the Hanazono font project and are distributed under the Hanazono Font License or the SIL Open Font License 1.1. Rebuild this rendering with the same command as above, adding `--hanazono` and choosing a new output directory.

On the recovered page, lexical retrieval selected the relevant line for both clauses. The learned ranker placed the component line **15th of 28** for the second clause. Its features measuring overlap between question and passage favoured the component line, but features computed from the passage’s own glyph counts gave the competing speech line a 6.67-point advantage. The final score difference was 6.63 points. These are score contributions on this example, with the trained weights fixed. [Lexical answer to the component question](hanazono/lexical-answer-2.png) · [Score decomposition](hanazono/ranking.json)
