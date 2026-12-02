# Pictured dictionary parts

This release pairs English headwords with their recorded final suffix and traditional Chinese headwords with a phonetic component identified in the *Shuowen Jiezi*. It supports a closed-set lexical test from an image. Each row preserves the headword, part, family, split and upstream record identifiers. The training split determines the answer inventory. [Trained reader and PNG interface](../../../models/dictionary_parts/) · [Original model outputs and evaluation](../../../references/dictionary_parts_result.md)

| File | Training headwords | Held headwords | Answer forms |
|---|---:|---:|---:|
| English | 46,578 | 11,878 | 212 |
| Chinese | 2,717 | 567 | 220 |

**English.** Each retained analysis has exactly two parts, a base followed by a suffix. Their printed surfaces concatenate exactly to a lowercase headword of 2–16 letters. All headwords sharing a base belong to the same split. Ambiguous eligible analyses and labels with fewer than eight training headwords are excluded. This is a dataset of transparent formations. It does not measure the causes of historical sound change or cover every sense of a word. The records derive from English Wiktionary contributors via Wiktextract and Kaikki and retain CC BY-SA 4.0. Look up a source record by the headword and etymology number. [English records](en.jsonl.gz) · [Upstream source register](../sources.json) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

**Chinese.** Each retained source record attributes one phonetic component to a single written character. Each headword belongs to one split. Source IDs point into the project's transcription of the Shuowen; the recorded component occurs before 聲, sometimes with an intervening 省 or 亦. The label gives the analysis in this source. Modern pronunciation may have changed. Input and answer shapes must exist in both Noto CJK evaluation faces. The classical text is public domain and the shuowen.org data are attributed under Apache-2.0. [Chinese records](zh.jsonl.gz) · [Source records](../zh/shuowen.jsonl.gz) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)

The records contain UTF-8 strings and stable splits. The renderer creates grayscale input frames and canonical answer bitmaps, with explicit font files, face indices and pixel dimensions. Standard training and held evaluation use the same public rows on every rebuild. All measured model answers are also available as indexed PNGs. [Renderer and release builder](../../../scripts/etym/dictionary_parts.py) · [Split counts and hashes](stats.json) · [Collected output bitmaps](../../../publication/ilm-nature/evidence/dictionary_part_answers.zip)

## Reference shelf

Private records retain a page or EPUB location and, for image regions, a pixel box and a PNG. A typical region contains part of a printed line, one or more glyphs, or an illustration. The crops have no inferred historical stage. High-confidence Chinese OCR lines are a separate transcription layer. The table reports qualified images after size checks, exact within-volume image deduplication and the exclusion of one damaged page.

| Supplied source | Physical extent | Qualified images | Text evidence |
|---|---:|---:|---|
| John Ayto, *Word Origins* | 577 pages | 173,191 | 6,971 page-linked plain entries |
| 金正基《英语词根词典》 | 503 pages | 98,954 | 3,550 plain entries; 195 exact, page-linked morpheme sequences |
| 金正基《英语词缀词典》 | 815 pages | 151,544 | 2,697 plain entries; 188 exact, page-linked morpheme sequences |
| 《新东方英语词根词典》 | 503 pages | Shared with Jin root | All 503 corresponding page thumbnails exceed correlation 0.95; separate file hash retained |
| 窦文宇、窦勇《汉字字源：当代新说文解字》 | 552 pages | 90,303 | 4,300 admitted OCR lines |
| Shared-folder copy of 《当代新说文解字》 | Same 552 pages | Shared with Dou | Identical file SHA-256 |
| 《汉字演变五百例》第2版 | 518 pages | 27,349 | 285 admitted OCR lines |
| 《图解汉字起源》 | 533 pages | 43,867 | 478 admitted OCR lines |
| 《汉字演变五百例及续编》 | 1,046 pages | 55,912 | 140 admitted OCR lines; physical page 590 quarantined after a decoder error |
| 《细说汉字：1000个汉字的起源与演变》 | 610 pages | 110,284 | 1,284 admitted OCR lines |
| 《甲骨文小字典》 | 23 EPUB spine items | 139 | 4,450 paragraph records; 3,538 entry blocks under 317 headings, including 106 image mentions |

The English parsers use the supplied page-linked *Word Origins* conversion, both Jin editorial JSONL files, and both source TeX transcriptions for the stricter morphology table. Earlier and editorial representations refer to the same editions. The EPUB records keep inline images at their position within the entry. Across the five Chinese scans, 6,487 of 84,241 candidate OCR lines passed the confidence and script filters. Optical review of 15 systematically selected lines found two character errors, corrected in the reviewed reading view with the original OCR preserved. Most accepted lines have only automated checks. The low yield on the illustrated evolution volumes limits their use as prose. [Source accounting](../reference_shelf_counts.json) · [Image exclusions](../reference_shelf_quality.json) · [Text counts](../reference_shelf_text.json) · [OCR counts](../reference_shelf_ocr.json) · [Checked page coordinates](../reference_shelf_spot_checks.json)

### Rebuild

Run these commands from the repository root. The private extraction accepts source-directory arguments documented by each command's help. Extraction needs the supplied books and editorial versions, PyMuPDF, OpenCV, Pillow, Beautiful Soup, pylatexenc, lxml and Tesseract with simplified Chinese data. The clean text, crops, page coordinates and recognizer examples reside in the ignored directory `data/etym/private/reference_shelf/`. GitHub carries the two openly sourced training files and aggregate findings.

```bash
python -m scripts.etym.dictionary_parts
python -m scripts.etym.prepare_reference_shelf
python -m scripts.etym.qualify_reference_shelf
python -m scripts.etym.clean_dictionary_text
python -m scripts.etym.read_scanned_pages
python -m scripts.etym.review_shelf_ocr
```

In each private SQLite file, `ink` contains the original extracted region and `clean_ink` indexes eligible region IDs. Join on `id`. The PDF coordinates refer to the raster dimensions recorded in `source_page.locator`. The English dictionaries expose `entry_plain`; the Jin editions also expose `morphology`. The five Chinese scans expose `ocr_reading`, whose boxes use the 1,100-pixel-wide OCR render. The EPUB exposes `entry_block`, whose ordered segments refer directly to `ink.id`. Separate quality layers make it possible to train on images while reserving transcriptions for supervision or inspection.
