# The count reader, Chinese

A language model with no gradient step: modified Kneser–Ney counts of orders one to four over characters, a recency-weighted cache of the page, and exact-match copying, mixed with seven weights fitted by EM ([E14](../../references/counts_cache_induction_result.md)). Code: [`ilm/reader.py`](../../ilm/reader.py).

| | This model (committed) | Unpruned, same text | Unpruned, 8× the text |
|---|---:|---:|---:|
| Training characters | 2²³ (8.4 million) | 2²³ | 2²⁶ (67 million) |
| Tables in memory | 61 MB | 292 MB | 1.5 GB |
| File | 18 MB | — | — |
| Build | 12 CPU-s + 30 CPU-s weight fit | 14 + 63 | 93 + 31 |
| Test bits per character (262,144 targets) | 6.026 | 5.860 | 5.270 |

* The committed model drops 4-grams and trigrams seen once, to fit in the repository. That costs 0.17 bits on Chinese. The figure is a packaging measurement, not a registered test; the registered results are the unpruned 5.860 (E14) and 5.270 (E22, secondary).
* Vocabulary: 22,298 characters (every character of the CJK Unified Ideographs block, the other characters of the training text, and one mark for anything else).
* Text: a pinned shard of Chinese Wikipedia (20231101), split by article.

## Use

```
python3 -m ilm.reader score --model models/reader_zh --text held.txt
python3 -m ilm.reader write --model models/reader_zh --prompt "中國歷史上" --chars 120 --png page.png
python3 -m ilm.reader read  --model models/reader_zh --image page.png --chars 120 --png next.png
```

`read` cuts a page image into 32×32 cells, reads each cell as the printed character it is nearest to, and continues the page as a new image. A page written by `write --png` is read back exactly.

Build a larger reader from any UTF-8 text, in any script:

```
python3 -m ilm.reader build --text corpus.txt --out models/reader_x
```

## What its writing looks like

Raw output, temperature 0.7, after 40 held-out characters ending "…第一輪在北京舉行（27":

> 55年10月，中国人民代表大会上，中国大陆的物质中，中国共产党中央委员会上，华国锋等。 1960年1月，中共中央军事委员会。1967年11

The phrases are well formed and the passage has no thread. A memory of four characters and a page cache predicts well and writes locally; it does not plan. Free writing is decoded with the usual rule that no run of four characters is written twice, because copying from the page otherwise locks into a loop.
