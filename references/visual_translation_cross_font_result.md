# A second typeface changes the English translations a Chinese encoder retrieves

The frozen translation encoder ranked the attached English translation first for **27 of 32** Chinese sources in Noto Sans CJK TC and **1 of 32** after the same text was rendered in Noto Serif CJK TC. Mapping each Serif glyph to the nearest pictured training glyph with the fixed Duan descriptor restored **25 of 32** first-place ranks. The resolver gained 24 top-one hits over raw Serif and lost none. All 32 original Sans vectors were byte-identical to the primary release, and all 32 original ranks reproduced. [Pre-render registration](visual_translation_cross_font_protocol.md) · [Source and vector freeze](evidence/visual_translation_cross_font/freeze.json) · [Paired ranks](evidence/visual_translation_cross_font/ranks.json)

| Encoder input | Tatoeba top 1 / 16 | Wiktionary top 1 / 16 | All top 1 / 32 | All top 8 / 32 | Mean reciprocal rank | Median rank |
|---|---:|---:|---:|---:|---:|---:|
| Original Sans | 15 | 12 | 27 | 27 | 0.8540 | 1 |
| Raw Serif | 0 | 1 | 1 | 3 | 0.0735 | 40.5 |
| Serif resolved to Sans prototypes | 14 | 11 | 25 | 27 | 0.8178 | 1 |

Each Chinese vector ranked the same 128 source groups in its domain. There were 143 attested English translations across the Tatoeba groups and 128 across the Wiktionary groups. Each group received its largest cosine over its alternatives, and an equal-scoring rival counted ahead of the attached group. A separate scalar calculation using the original teacher indices reproduced the ranks. Against raw Serif, resolution improved the attached group’s rank on 30 sources, left one rank unchanged and worsened one. Against canonical Sans, two top-one hits remained lost. [Domain counts, pairwise comparisons and numerical checks](evidence/visual_translation_cross_font/result.json) · [Scoring code](../scripts/score_visual_translation_cross_font.py)

## Which pictured glyphs transferred?

Both fonts rendered all 253 positions. Every Serif tile differed from its Sans counterpart, and none was byte-identical to any of the 5,736 FIT prototypes. Of 175 distinct original Sans shapes, 172 had a prototype. The resolver recovered **164/172** supported shapes and **238/250** supported positions. The three original shapes absent from FIT occurred once each on three Wiktionary sources. Across all positions, recovery was **163/170** for Tatoeba and **75/83** for Wiktionary. Twenty-two entire resolved strips were byte-identical to the canonical PNG. [Frozen strips in all three renderings](evidence/visual_translation_cross_font/sources.zip) · [Source IDs and image addresses](evidence/visual_translation_cross_font/sources.json) · [Source credits and terms](evidence/visual_translation_partition/ATTRIBUTION.md)

The resolver compared each 32×32 input cell to the complete FIT prototype bank using the original Duan 512-component Eye descriptor and its fixed maximum-dot-product rule. The first prototype in SHA order wins an exact tie. The translation codec also admits ordinary spaces. Twelve FIT shapes have multiple possible Unicode readings in the upstream character inventory; no original or selected prototype on this panel had multiple listed readings, and no assessed cell tied at the maximum. The recovery counts measure physical shape identity. [Per-glyph mappings and ambiguous labels](evidence/visual_translation_cross_font/glyphs.json) · [Duan method](duan_cross_font_protocol.md)

The 32 sources had already been reserved and assessed in the TRAIN-internal translation study. Original source readings reproduced the canonical PNGs before the Serif stimuli were constructed. Both regular TC faces used face index 3, the original 26-pixel BASIC layout and shared baseline in aligned 32-pixel cells. This comparison measures English group retrieval under one digital typeface substitution. It supplies no free-translation or meaning judgments and leaves performance on unsegmented print and handwriting open. The encoding and scoring ran on one CPU core under a 4 GiB cap. [Original panel](visual_sentence_translation_assessment_protocol.md) · [Rendering and encoder code](../scripts/freeze_visual_translation_cross_font.py)

## Using the resolver

The standalone resolver takes an unpadded, 32-pixel-high grayscale translation PNG and writes the chosen FIT glyph images in the same order. It loads the released translation ink bank. Both fixed CLI replays, one per domain, produced byte-identical archived resolved strips. [Resolver](../scripts/resolve_visual_translation_ink.py) · [Replay hashes](evidence/visual_translation_cross_font/result.json)

```sh
python -m scripts.resolve_visual_translation_ink --source serif.png --output resolved.png
```
