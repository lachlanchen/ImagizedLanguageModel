# Font-dependent readback of pictured dictionary requests

The primary optical reader recovered all four fields on **1,510/1,510 primary pages and 0/1,510 Liberation Serif pages**. The alternate pages contain the same four strings, drawn in the same cells. The unmodified reader recovered 53,420 of 119,445 printed characters (44.72%) in the alternate face. Most character errors reached the writer through the long base-definition field. Supplying the exact alternate atlas at the registered rendering size recovered the original primary PNG byte for byte on every page. [Protocol](derivative_source_font_protocol.md) · [Receipt and substitution counts](evidence/derivative_source_fonts/result.json)

| Source-only measure | DEV | TEST |
|---|---:|---:|
| Primary pages, all fields correct | 699/699 | 811/811 |
| Primary characters correct | 54,833/54,833 | 64,612/64,612 |
| Raw alternate characters correct | 24,414/54,833 | 29,006/64,612 |
| Raw alternate derivative field exact | 3/699 | 0/811 |
| Raw alternate base field exact | 6/699 | 12/811 |
| Raw alternate affix field exact | 79/699 | 100/811 |
| Raw alternate base definition exact | 0/699 | 0/811 |
| Raw alternate pages, all fields correct | 0/699 | 0/811 |
| Known alternate face, original primary pixels and PNG bytes exact | 699/699 | 811/811 |

Every primary PNG matched the source preparation and the independent reservation. The count includes spaces between printed words and excludes white grid padding after a field. The original reader uses normalized optical similarity when a cell misses its reference atlas. On the first DEV page it read the alternate-face affix `-ness` as `-Ke<<`. The first TEST page had `un-` read as `6K-`. Both original font versions and every field decision are preserved. The source audit took 13.04 seconds on one CPU core. [Per-page counts](evidence/derivative_source_fonts/sources.jsonl.gz) · [Original source PNGs](evidence/derivative_source_fonts/specimens.zip) · [Readbacks](evidence/derivative_source_fonts/specimens.json)

The optional adapter requires the caller to identify the face. It accepts only a single grayscale four-row PNG where every 16 × 24 tile exactly matches the declared atlas and the full page re-renders identically in that face. This detects unsupported tiles, inconsistent typefaces, and extra padding or noncanonical spacing. The experiment used two specific installed font files, point size and rasterizer. It establishes equivalence of their normalized model inputs for this codec. General font recognition, arbitrary document layouts and definition quality require separate measurements. [Adapter](../ilm/derivative_source_adapter.py) · [Tests](../tests/test_derivative_source_adapter.py) · [Translation from typographic fields to predictions](../docs/define-derivative.md)
