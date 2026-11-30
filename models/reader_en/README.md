# The count reader, English

The same program as [the Chinese reader](../reader_zh/README.md), built from English text with nothing changed ([E47](../../references/english_reading_result.md)). No gradient step.

* modified Kneser–Ney counts of orders one to four over characters;
* the training text itself, searched through a suffix array (the copy memory of [E31](../../references/suffix_memory_result.md));
* a recency-weighted cache of the page and exact-match copying inside the page.

The page image of E34 is left out: on English letters it is worth 0.003 bits.

| | |
|---|---|
| Text | WikiText-2, raw (Wikipedia, CC BY-SA): 10,892,990 training characters, 1,014 distinct |
| Test loss | **2.155 bits per character** on 1,285,568 test characters (2.505 with the copy memory off) |
| Files | 4.0 MB (counts 1.2 MB, text 2.8 MB) |
| Build | `python3 scripts/build_reader_en.py`, about four CPU-minutes |

It reads a page image cell by cell in any typeface, and then gets used to the page: every distinct picture on the page is given the sign the whole page supports ([E49](../../references/page_decides_result.md)). On 38 faces it had never seen, including italics, handwriting-like faces, a connected cursive and a blackletter, the median page is read at 99.9% of its characters.

```
python3 -m ilm.reader write --model models/reader_en --prompt "The history of " --chars 200
python3 -m ilm.reader read  --model models/reader_en --image page.png --cols 40
python3 -m ilm.reader score --model models/reader_en --text held.txt
```

`read` expects one character per 32×32 cell (`--cols` cells per row), dark ink on a light page. `--rule e45` gives the earlier rule, `--rounds 0` the first reading alone.

With `--lines` the image is an ordinary page of printed lines, at any size, with nothing cut out:

```
python3 -m ilm.reader read --model models/reader_en --image printed_page.png --lines
```

The reader finds the lines, their baseline and the size of the letters, cuts each line into pieces and reads it, lets the page decide what its pieces are, and reads once more with the page's own letters as examples ([E53](../../references/line_reading_result.md), [E54](../../references/line_cuts_result.md): 99.4% of an upright page's characters on 46 typefaces never seen, 99.3% in italics; [E55](../../references/page_image_result.md) for page images at several sizes). Tested on Latin print drawn clean and level, not on photographs.
