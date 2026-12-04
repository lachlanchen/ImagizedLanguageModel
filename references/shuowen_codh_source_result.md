# Original seal heads and their glosses in the 1873 Shuowen

All **24 of 24** sampled seal crops appeared as primary entry headings on the original printed page, with the linked Xu explanation readable directly below. The prespecified threshold was 20. The comparison qualifies a pool of **9,404 candidate links** for a prospective lexical reading study. Direct page verification applies to the 24 sampled links. The review covered the substantive opening, which can be shorter than the full entry. [Protocol](shuowen_codh_source_protocol.md) · [Individual page readings, coordinates and hashes](evidence/shuowen_codh_source/page_audit.json)

The first sampled crop, 俇, heads a column opening 遠行也, “to travel far.” The column continues 从人狂聲, the graphic analysis. The narrower type below gives the pronunciation. The JPEG alone contains the head. The page supplies evidence for assigning its explanation. The same audit identified an alternative gloss introduced by 一曰 under 緦 and a quotation introduced by 詩曰 under 𢘁. Local punctuation and historical graph forms can differ from the print. [Original unmodified 俇 crop](evidence/shuowen_codh_source/sample_01_original.jpg) · [Original page in Kyoto](http://kanji.zinbun.kyoto-u.ac.jp/db-machine/toho/L/A0280373.jpg) · [Transcription entry 5169](https://github.com/shuowenjiezi/shuowen/blob/6553a350763ce4feca2c5d1cc2cad7e594dc2975/data/5169.json)

## Which links can be used

| Evidence | Count | Interpretation |
| --- | ---: | --- |
| Catalogued crop with original JPEG and coordinates | 10,403 | Every publisher occurrence, across 627 source pages and 10,356 literal head codes |
| Single crop for its code and a single nonempty primary entry | 9,413 | Direct character match to the local transcription |
| Conservative primary candidate | 9,404 | Also excludes a head recorded as a variant of another Xu entry |
| Directly verified primary heading and opening | 24/24 inspected | One preselected head per printed page, within the conservative pool |
| Catalogued outside the conservative pool | 999 | Original image and all primary or variant matches remain available |

Of the 10,403 crops, 900 had no literal primary entry, 9,477 matched one entry, and 26 matched two. The transcription explicitly lists a variant matching the catalog code for 525 occurrences. Twenty-nine had both a primary and a competing variant role, including nine that otherwise passed the single-crop, single-entry rule. Forty-seven codes each had two different crops. Every JPEG had a distinct byte digest and a distinct dimension-bound decoded RGB digest. These checks measure exact identity only. [Preparation receipt](evidence/shuowen_codh_source/preparation.json) · [Complete occurrence ledger](evidence/shuowen_codh_source/sources.jsonl.gz)

CODH records a present-day head code for the historical form. The book-specific usage note covers headings, forms within explanations and variants. Some codes reflect later developments of the graph. The released coordinate table gives the same block ID, character ID and overlap flag for every occurrence, with no explicit role column. Row 10,326 for 諈 records its page and origin but leaves width and height blank. Its JPEG measures 136 × 175 pixels. The adapter preserves both the blank fields and the measured dimensions. Coordinates in the publisher table use a different resolution from the Kyoto web images. The page audit supplies separate rectangles in the web images. [Publisher book record and source ZIP](https://codh.rois.ac.jp/tensho/book/TE00039/) · [Page audit](evidence/shuowen_codh_source/page_audit.json)

## What was checked

The registered sample ranked original member names and admitted one head per page. The earlier feasibility example 丕 was excluded. One model reader saw the linked transcription and visually compared each original crop, the surrounding printed column and its opening. The case ledger records wording, graph differences and neighboring entries that could cause confusion. A separate computational pass authenticated all original pages and compared the released crops with their recorded rectangles. With box resampling, the smallest grayscale correlation was 0.907. Correlation checks placement. The judgments about entry role and meaning come from the page readings. The review had no second reader or human adjudication. It supports a claim about this printed dictionary edition. [Sample addresses](evidence/shuowen_codh_source/review_ids.json) · [Replay receipt](evidence/shuowen_codh_source/replay.json)

## Access and reproduction

Download the individual v2 ZIP to `artifacts/shuowen_codh_source/TE00039.zip`. Its 132,332,768 bytes have SHA-256 `d6226629d7b46613a0838a1c4b9866767433012bb01080d16d2e915c851e0ede`. The source adapter returns original JPEG bytes. Each ID is the complete original ZIP member name and each occurrence carries the two verbatim CSV records, code, pixel and byte digests, original row number and every literal Xu link. The separate `xu_entries()` iterator yields the local transcription in entry order. Its `text` is the upstream `explanation`. Variant text, pronunciation and Xu Xuan or Xu Kai notes have separate fields. Structural fields such as `formation` are derived annotations. A direct address-by-address comparison reproduced head, explanation, volume, radical, pronunciation, notes and variants for all 9,833 upstream records. [Adapter](../scripts/etym/shuowen_codh_source.py) · [Local Xu table](../datasets/ilm_etym/zh/shuowen.jsonl.gz) · [Upstream transcription revision](https://github.com/shuowenjiezi/shuowen/tree/6553a350763ce4feca2c5d1cc2cad7e594dc2975)

```python
from scripts.etym.shuowen_codh_source import sources, crop_archive, xu_entries

rows = list(sources())
with crop_archive() as original_jpeg:
    image_bytes = original_jpeg(rows[0]["id"])
entries = {entry["id"]: entry for entry in xu_entries()}
```

Run `python3 -m scripts.etym.shuowen_codh_source --output /tmp/codh-rebuild` to reproduce the source ledger, sample and preparation receipt. For the independent replay, download the pinned upstream tarball and the 24 Kyoto JPEGs at the exact `cases[].source_url` addresses in the page audit. Save each page as `source_image + ".jpg"` in the page directory. All three sources are checked against their digests. [Upstream tarball](https://codeload.github.com/shuowenjiezi/shuowen/tar.gz/6553a350763ce4feca2c5d1cc2cad7e594dc2975) · [Replay code](../scripts/verify_shuowen_codh_source.py)

```sh
python3 -m scripts.verify_shuowen_codh_source \
  --xu-archive artifacts/shuowen_codh_source/shuowen-6553a350.tgz \
  --page-dir artifacts/shuowen_codh_source/page_audit
```

**Credit and terms.** Xu Shen wrote the dictionary. Xu Xuan and colleagues revised it. The photographed volume is the Chen Changzhi, Panyu, Tongzhi 12 (1873) edition held at Kyoto University’s Institute for Research in Humanities and published online by its Eastern Classics Digital Library. The Seal Character Dataset credits the National Institute of Japanese Literature for collection and CODH and the International Institute for Digital Humanities for processing. Its crops are released under CC BY-SA 4.0. The original sample JPEG here retains its publisher bytes. The derived crop ledger carries the same attribution and share-alike terms. Shuowen.org distributes its digital transcription under Apache-2.0. [Kyoto collection](http://kanji.zinbun.kyoto-u.ac.jp/db-machine/toho/html/A028menu.html) · [Dataset DOI](https://doi.org/10.20676/00000390) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [Transcription license](https://github.com/shuowenjiezi/shuowen/blob/6553a350763ce4feca2c5d1cc2cad7e594dc2975/LICENSE)
