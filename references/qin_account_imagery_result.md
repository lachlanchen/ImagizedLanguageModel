# Locating numbered Cambridge oracle-bone readings on the artefacts

Two multi-account bones yield four individually localized photographic regions with an English reading. CUL1 front 1 and 2 distinguish dates. CUL43 accounts 1 and 2 distinguish a burnt offering to the Western Power with an adverse outcome from a favorable reading about mobilization. The original photographs preserve the sign positions, pigment, damage and gaps between groups. A single model reviewer matched these four regions to Qin’s drawings and numbered readings. All four crop boundaries are reviewer annotations. [CUL1 photographs](https://cudl.lib.cam.ac.uk/iiif/MS-CHI-BONES-CUL-00001) · [CUL43 photographs](https://cudl.lib.cam.ac.uk/iiif/MS-CHI-BONES-CUL-00043) · [Qin’s dissertation](https://doi.org/10.17863/CAM.135732)

| Inspected material | First 20 eligible multi-account bones | Three complete single-account controls |
|---|---:|---:|
| PDF pages in accession entries | 45 | 5 |
| Whole-face or whole-piece vector drawings | 24 | 3 |
| Numbered rows of editorial sign type | 87 | 3 |
| Rows with a previously detected English block | 80 | 3 |
| Original library photographic canvases | 40 | 6 |
| Publisher-supplied numbered spatial regions | 0 | 0 |
| Paired photograph and drawing regions verified here | 4 | 2 |

The registered sample includes every numbered row on the first 20 eligible multi-account carriers in catalogue order, plus CUL13, CUL60 and CUL74. The four localized multi-account rows give a lower bound on recoverable regions. Eighty-three multi-account rows remain without certified tight photographic boxes in this release. Typography and whole-side attribution can still be checked for those rows. The sign geometry was read by one model reviewer without an Egyptological or Chinese palaeographic credential. The sample gives no estimate for the other Cambridge bones. [Registration](qin_account_imagery_protocol.md) · [Per-account ledger](evidence/qin_account_imagery/locations.jsonl.gz) · [Count receipt](evidence/qin_account_imagery/qualification.json)

## What the edition actually provides

Qin describes his vector tracings and his archaic transcription as separate stages on printed pages 176–177. The former preserve the layout on the object. The latter put the graphs of each numbered unit in reading order above its modern transcription and any translation. Of the 87 multi-account rows, 80 use the embedded Oracular typeface, six combine it with the embedded seal typeface and one uses seal alone. Thus **all 87 numbered rows are extractable as editorial sign images**. None is a publisher-labelled rectangle of separately traced original strokes. A dashed outline in a drawing, such as CUL16 on PDF page 243, carries no account-to-rectangle key. The ledger records the actual Form XObject, page and rectangle for each drawing and the page, rectangle, fonts and rendering hash for each numbered row. [Edition](https://www.repository.cam.ac.uk/items/17e6671a-f5bc-4757-9d71-e1765936f386) · [Extraction script](../scripts/etym/audit_qin_account_imagery.py)

Three multi-account carriers have exactly one numbered **reverse** unit. CUL4 reverse 1 gives the harvest reading on PDF page 217. Its three graphs run down the narrow reverse drawing on page 216, beside the chain of hollows visible on photographic canvas 2. The lower mark is worn in the checked photograph. CUL1 reverse 1 has an editorial reconstruction at the broken tip of the lunar-eclipse account. CUL42 reverse 1 has a missing date graph and a restored reading. All three can be assigned at face level. None enters the four tightly localized intact multi-account readings above. [CUL4 photographs](https://cudl.lib.cam.ac.uk/iiif/MS-CHI-BONES-CUL-00004) · [CUL42 photographs](https://cudl.lib.cam.ac.uk/iiif/MS-CHI-BONES-CUL-00042)

## Photographic specimens

Coordinates below are half-open pixel rectangles on the exact Cambridge derivative recorded in the ledger, with the origin at top left. PDF pages are one-based from the beginning of the deposited file.

| Account | Physical source | Photo rectangle (left, top, right, bottom) | Drawing / numbered row, PDF pages |
|---|---|---|---|
| CUL1 front 1 | Canvas 1, 1000 × 1798 | 413, 1226, 545, 1598 | 210 / 212 |
| CUL1 front 2 | Same canvas | 407, 930, 584, 1228 | 210 / 212 |
| CUL43 no. 1 | Canvas 1, 784 × 2000 | 324, 1175, 500, 1643 | 294 / 295 |
| CUL43 no. 2 | Same canvas | 338, 713, 477, 991 | 294 / 295 |
| CUL60 no. 1, control | Canvas 1, 1000 × 1772 | 352, 573, 580, 1383 | 326 / 326 |
| CUL74 no. 1, control | Canvas 1, 1000 × 1879 | 230, 950, 506, 1336 | 357 / 357 |

The first success, CUL1 front 1, occupies the lowest red compartment above the chipped base. The hooked crossed mark and long terminal stroke both match the drawing. The adjacent account above the divider contains the branching sign, parallel strokes and crescent of front 2. The first unresolved tight region, front 3, shares a crowded upper area with related divinations. Assigning one rectangle by printed order would leave its boundaries uncertain. CUL43 supplies a stronger test of meaning because its two isolated groups have different propositions. The lower six-sign and central four-sign islands have different endpoints and internal strokes. In the controls, CUL60 and CUL74 yielded localized regions, while CUL13 retains its earlier whole-piece attribution. [Source images and hashes](evidence/qin_account_imagery/locations.jsonl.gz) · [Earlier whole-piece qualification](historical_inscription_translation_sources.md)

## Rubbings, geography and access

All 23 Cambridge manifests expose two photographs, one document-level range and full-canvas painting targets. The 23 associated TEI records have 46 surfaces and zero spatial zones. Only CUL1 advertised annotation-list URLs, and both returned HTTP 404. No accession-linked rubbing or catalogue card in the inspected records supplied numbered geometry. CUL1 also links a 3D view. Qin’s public Jingyuan rubbing viewer identifies its 10,077 images as the previously used OBIMD collection. These Cambridge accessions were selected for literal Heji numbers outside that inventory. Jingyuan’s geographic page maps where collections are held. Historical rubbings and the possibility of unpublished annotations remain outside this audit. [CUL1 TEI](https://services.cudl.lib.cam.ac.uk/v1/metadata/tei/MS-CHI-BONES-CUL-00001/) · [Jingyuan rubbing viewer](https://oracular.azurewebsites.net/transcriptions) · [Collection map](https://oracular.azurewebsites.net/vis/geo)

Cambridge University Library identifies CC BY-NC 4.0 for the images and CC BY-NC 3.0 for its metadata. The Cambridge repository marks Peichao Qin’s dissertation all rights reserved. Only addresses, measurements, hashes and review findings are included in the public ledger. The local source cache is `artifacts/historical_translation_audit/`. Rendered specimen pairs are `artifacts/qin_account_imagery/cul{number}-{side}-{ordinal}-{photo,trace}.png`; the ledger records each exact stem. The edition supplies interpretations, including reconstructions and uncertainties. Using those translations as redistributable labels would require a suitable rights basis. [Library attribution](https://cudl.lib.cam.ac.uk/iiif/MS-CHI-BONES-CUL-00001) · [Dissertation record and rights](https://www.repository.cam.ac.uk/items/17e6671a-f5bc-4757-9d71-e1765936f386)
