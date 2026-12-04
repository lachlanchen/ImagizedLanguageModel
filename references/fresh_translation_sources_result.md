# A new Mandarin translation cohort from Tatoeba

The 28 November 2026 Tatoeba export yielded 128 credited Mandarin sentences in 128 distinct translation families, with 142 directly linked English alternatives. The Mandarin originals span 4–85 pictured cells. The fixed selection took 32 from each length quartile among 4,373 eligible families whose contributor marked the Mandarin as original and for which an English sentence listed that Mandarin as its basis. The metadata explicitly links 141 of the 142 alternatives in this direction. The remaining alternative has a direct translation link. Thirty Mandarin accounts and 53 English accounts contributed the selected sentences. Contributor metadata records attribution and declared direction. It supplies no independent verification of authorship. [Registration](fresh_translation_sources_protocol.md) · [Source credits and license](evidence/fresh_translation_sources/ATTRIBUTION.md)

The census covered 78,332 direct Mandarin–English links in 61,016 connected components. Historical matches vetoed entire components, including other linked sentences. Matching covered upstream sentence and base-family IDs where available, literal and normalized text, both Chinese script conversions and native ink. The rows below overlap. Their union excluded 26,253 components and 37,588 links. [Per-key overlap counts and upstream hashes](evidence/fresh_translation_sources/preparation.json)

| Earlier material | Direct links matched | Components excluded | Links in excluded components |
|---|---:|---:|---:|
| Complete ManyThings snapshot, 32,028 pairs | 36,614 | 26,072 | 37,255 |
| Bilingual FIT, 59,898 links | 35,938 | 25,589 | 36,654 |
| Previous internal queries, 271 links | 193 | 132 | 243 |
| Other links reserved with those queries, 483 | 30 | 11 | 76 |
| Prior PAWS fingerprints | 0 | 0 | 0 |

A second traversal recovered the selected order and reproduced all 128 source PNGs and 142 English PNGs byte for byte. None of the 274 linked nodes in the selected components intersected the screened material. Five Mandarin sentences were created after the earlier ManyThings snapshot. Freshness here concerns the enumerated project data. Tatoeba is public and exposure during external model pretraining is unknown. [Independent recount](evidence/fresh_translation_sources/recount.json) · [Recount implementation](../scripts/etym/recount_fresh_translation_sources.py)

The 116 single-reference, ten two-reference and two three-reference queries retain every eligible direct alternative. English references span 8–277 cells. For three sources every reference exceeds the writer’s 192-cell limit. The source-only iterator `scripts.etym.fresh_translation_sources.inputs()` yields an ID, domain, component, PNG bytes and Chinese reading. The separate `references(freeze_path=..., freeze_sha256=...)` iterator authenticates the output freeze and cohort before returning reference images, readings, contributor credits and original IDs. The English archive stays outside the public source release. [Source manifest](evidence/fresh_translation_sources/sources.jsonl) · [Original source PNGs](evidence/fresh_translation_sources/sources.zip) · [Data API](../scripts/etym/fresh_translation_sources.py)
