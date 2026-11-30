# The count reader, Chinese

A language model with no gradient step. It has three memories of its training text and a memory of the page:

* modified Kneser–Ney counts of orders one to four over characters ([E14](../../references/counts_cache_induction_result.md));
* a picture of what the page is about, matched against a picture kept for every character, which tilts the counts towards characters that fit the page's subject ([E34](../../references/page_image_result.md));
* the training text itself, searched through a suffix array: it proposes what followed the longest match (4 to 24 characters) of the recent text anywhere in that text ([E31](../../references/suffix_memory_result.md));
* a recency-weighted cache of the page and exact-match copying inside the page.

They are combined with weights fitted by EM on development text. It reads a page image in any typeface with an eye that has no trained weight ([E39](../../references/reading_eye_result.md), [E40](../../references/eye_pose_result.md)). Code: [`ilm/reader.py`](../../ilm/reader.py), [`ilm/eye.py`](../../ilm/eye.py), [`ilm/page_image.py`](../../ilm/page_image.py), [`ilm/suffix_memory.py`](../../ilm/suffix_memory.py).

| System | Training characters | Stored | Test bits per character (262,144 targets) |
|---|---:|---:|---:|
| **This model (committed)**: pruned counts, page image, copy memory | 2²⁴ (16.8 million) | 53 MB of files (counts 32 MB, page image 8 MB, text 13 MB) | **5.406** |
| The same with the copy memory switched off | 2²⁴ | 40 MB | 5.636 |
| Without the page image (the model committed before) | 2²⁴ | 45 MB | 5.529 |
| Pruned counts only, half the text (the first committed model) | 2²³ | 18 MB | 6.026 |
| E14 count system, unpruned (registered) | 2²³ | 292 MB in memory | 5.860 |
| E37, unpruned counts, page image and copy memory (registered) | 2²³ | | 5.658 |
| E31, unpruned counts and the copy memory (registered) | 2²⁶ (67 million) | 2.0 GB in memory | 5.067 |

* The committed model drops 4-grams and trigrams seen once so that it fits in the repository; the copy memory gives back more than that costs. Its figures are packaging measurements (`scripts/measure_reader.py`), not registered tests. The registered results are the last three rows.
* Build: 29 CPU-seconds for the counts, 265 for the page image (most of it choosing its strength on development text), 97 for the copy memory, on two threads. The suffix array is rebuilt the first time the model is used (about 20 CPU-seconds) and kept beside the model as `suffix_cache.npy`, which is not committed.
* Vocabulary: 22,298 characters (every character of the CJK Unified Ideographs block, the other characters of the training text, and one mark for anything else).
* Text: a pinned shard of Chinese Wikipedia (20231101, CC BY-SA 4.0), split by article; the model's `text.xz` is the first 2²⁴ characters of the training split as character numbers.

## Use

```
python3 -m ilm.reader score --model models/reader_zh --text held.txt
python3 -m ilm.reader write --model models/reader_zh --prompt "中國歷史上" --chars 120 --png page.png
python3 -m ilm.reader read  --model models/reader_zh --image page.png --chars 120 --png next.png
python3 -m ilm.reader read  --model models/reader_zh --image handwritten.png --memory models/eye_memory_zh
```

`read` cuts a page image into 32×32 cells, reads them in any typeface with the eye and the model's own sense of what fits, gets used to the page (the same form is one sign), and continues the page as a new image. With `--memory` it also reads handwriting and six historic stages of Chinese writing from stored examples. A page written by `write --png` is read back exactly.

Build a reader from any UTF-8 text, in any script:

```
python3 -m ilm.reader build --text corpus.txt --page-image --copy --out models/reader_x
```

The 2²⁶-character system of E31 is built the same way from the prepared stream (about 300 CPU-seconds, 6.4 GB):

```
python3 -m ilm.reader build --stream data/zh_glyph/train_extended.npy --omega data/zh_glyph/omega.json \
        --dev data/zh_glyph/dev.npy --chars 67108864 --copy --out data/reader_zh_2p26
```

## What its writing looks like

Raw output, temperature 0.7, seed 1, after 40 held-out characters ending "…朝核六方會談第一輪在北京舉行（27日":

> ，政府改組為國民政府行政院，1990年代起，中國大陸地區的東正教會：聖十字架。　在陆地上，通过了中央委员会。　1980年代以來，原子的共同體　1993年：克里斯托弗·哥伦比亚大学校长（1997年

The phrases are well formed and the passage has no thread. Counts of four characters, a page cache and copied phrases predict well and write locally; they do not plan.

Two decoding rules apply to free writing, and only to writing:

* no run of four characters is written twice, because copying from the page otherwise locks into a loop;
* no run of more than 12 characters is taken from the training text (`--max-copy`), because a model that keeps its text would otherwise recite it. Without this rule the sample above continues a Wikipedia passage on Marx word for word.
