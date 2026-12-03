# Reading Duan's commentary in a second typeface

Changing the printed page and note from Noto Sans CJK TC to Noto Serif CJK TC reduced the frozen reader's exact clause selections from 820 to 618. Matching the new ink to glyphs pictured in training recovered 801 correct answers on the same 1,000 notes. The printed words, candidate order and checkpoint stayed fixed. Each answer quotes the selected clause in the typeface of the input page. [Registration, committed before rendering](duan_cross_font_protocol.md) · [Original assessment](duan_commentary_result.md)

| Reader and input | Correct notes / 1,000 | Mean accuracy across 409 headwords | Adapted gains / losses against this reader | Adapted difference in percentage points, paired 95% interval |
|---|---:|---:|---:|---:|
| Adapted reader, Serif | 801 | 83.08% | — | — |
| Original reader, Serif | 618 | 63.93% | 274 / 91 | +19.15 [+15.83, +22.47] |
| Lexical matching, Serif | 696 | 72.16% | 198 / 93 | +10.93 [+8.10, +13.78] |
| Original reader, Sans | 820 | 84.60% | 30 / 49 | −1.51 [−3.26, +0.20] |

Both registered lower bounds exceeded zero in 10,000 paired headword bootstrap draws. The first gain over the original Serif reader was 祔, for which adaptation recovered 後死者合食於先祖。. The first loss was 䄟, for which it quoted 䄟數祭也。 in place of 从示。毳聲。讀若舂麥爲㯔之㯔。. The release includes both original pages, notes and replies. A separate pixel recount checked all 3,000 Serif answers, 2,427 distinct PNGs and all six pairwise tables. [Score](evidence/duan_cross_font/score.json) · [First gain and loss](evidence/duan_cross_font/specimens.zip) · [Pixel recount](evidence/duan_cross_font/pixel_recount.json)

All 3,389 distinct assessed signs rendered in Serif. For 3,042 signs the original Sans ink had a prototype among the 8,825 distinct TRAIN tiles. The fixed eye descriptor recovered the corresponding Sans tile for 2,908/3,042 (95.59%), accounting for 6,425/6,826 page cells and 37,627/40,252 query cells. The other 347 signs lacked a TRAIN prototype. They occurred in 110 page cells and 707 query cells and affected 374 of the 1,000 page–note pairs. Across all cells, 44,052/47,895 (91.98%) mapped to the original Sans tile. Page counts include each distinct entry once. The comparison reuses previously assessed content and covers one digital typeface change on aligned cells. New entries, handwriting, segmentation and free composition need separate tests. [Glyph ledger](evidence/duan_cross_font/glyphs.jsonl.gz) · [Source and font provenance](duan_commentary_preparation_result.md)

The opt-in command below reads two native PNGs. The fixed descriptor compares each tile with TRAIN ink by cosine. Only the resulting prototype keys enter the original reader. A caller needs the frozen weights and prototype bank. Font files and edition spelling are used during stimulus preparation only. The full emission freeze took 28.16 seconds and 780,432 KiB peak RSS on one CPU. [CLI](../scripts/write_duan_cross_font.py) · [Prototype bank](../models/duan_cross_font/train_tiles.bin.gz) · [Frozen choices and hashes](evidence/duan_cross_font/freeze.json)

```sh
python -m scripts.write_duan_cross_font --page page.png --note note.png --output quote.png
```
