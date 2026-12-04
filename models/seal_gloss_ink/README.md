# Typeset ink for the Shuowen gloss writer

The painter covers every character in the **5,626 FIT opening clauses** and the radical field of each linked entry. The openings contain 15,912 character positions and 2,967 distinct spellings, including 138 supplementary-plane characters. The radical field has 474 distinct spellings, including 38 supplementary-plane characters. Across both fields, all 3,181 code points produced distinct, nonempty 32 × 32 tiles. This inventory measures FIT coverage. [Manifest](manifest.json) · [Original FIT rows](../../references/evidence/shuowen_seal_gloss_data/fit.jsonl.gz)

```python
from pathlib import Path
from ilm.seal_gloss_ink import Ink, UnsupportedInk

painter = Ink.load("models/seal_gloss_ink")
text = "玪𤨙也"
info = painter.coverage(text)
if info["supported"]:
    Path("opening.png").write_bytes(painter.render(text))
```

`render(text)` returns a grayscale PNG with one 32-pixel cell per Unicode code point in its original order. An empty string returns a 1 × 32 white PNG. Unsupported characters raise `UnsupportedInk` with the distinct characters in `.missing`. The `coverage` result gives a key or `None` at each position, the missing spellings, and every known spelling for physically ambiguous glyphs. `painter.keys` maps Unicode characters to SHA-256 keys. `painter.palette[key]` is 1,024 bytes of row-major ink with zero background. PNG display intensities are inverted. Compare the Unicode strings for spelling identity and the tile keys for image identity. [Glyph and font addresses](glyphs.json) · [Native palette](tiles.bin.gz)

The upper-level source is the archived Shuowen.org transcription of Xu Shen’s dictionary. Only the existing FIT projection supplied the opening and radical strings. The PNGs reproduce modern typefaces. The historical seal photograph belongs to the input side of the dictionary task. [Transcription and licence](https://github.com/shuowenjiezi/shuowen/tree/6553a350763ce4feca2c5d1cc2cad7e594dc2975) · [Historical source and credits](../../references/shuowen_codh_source_result.md)

The painter retains the project’s Noto Sans CJK TC face, 26-pixel outline size and shared baseline. The installed Noto face serves 3,025 characters. HanaMinA supplies eight more and HanaMinB supplies the remaining 148. Preparation checks the font file hash, cmap mapping, nonzero glyph ID, nonempty ink, dimensions, and missing/replacement glyph bitmaps. Loading the released palette needs Pillow and the two asset files. The manifest also authenticates the original font notices. [Noto notice](fonts-noto-cjk.LICENSE.txt) · [GlyphWiki/Hanazono notice](fonts-hanazono.LICENSE.txt) · [Prior cell layout](../../scripts/etym/prepare_duan_commentary.py)

A fresh CPU process reconstructed each tile from its FreeType bitmap and compared each full PNG to the restored painter. All 11,252 strips reproduced byte for byte. The full FIT row ledger records the PNG hash for each field. The first supplementary-plane opening and radical in FIT order are preserved below. [Replay receipt](../../references/evidence/seal_gloss_ink/replay.json) · [FIT PNG addresses](../../references/evidence/seal_gloss_ink/fit_rows.jsonl.gz)

| FIT witness | Actual PNG |
|---|---|
| Opening 玪𤨙也, Xu entry 159 | ![Opening 玪𤨙也](../../references/evidence/seal_gloss_ink/gloss_with_supplementary.png) |
| Radical 𧮫, Xu entry 1443 | ![Radical 𧮫](../../references/evidence/seal_gloss_ink/radical_with_supplementary.png) |

The bounded build took 1.717 seconds wall time. In the fresh replay, palette restore took 0.0533 seconds and 11,252 render-and-encode calls took 1.155 seconds in total. The complete replay took 3.771 seconds, peaked at 63,205,376 bytes in its cgroup, and used zero swap. These times cover the spelling renderer. [Builder](../../scripts/prepare_seal_gloss_ink.py) · [Independent replay](../../scripts/replay_seal_gloss_ink.py)
