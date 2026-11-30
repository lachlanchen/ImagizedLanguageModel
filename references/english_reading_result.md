# E47 result: the same model on English

Protocol: [english_reading_protocol.md](english_reading_protocol.md), registered before the code. Evidence: `references/evidence/e47_english/result.json`. Script: `scripts/e47_english.py`. Text: WikiText-2 raw, 10,892,990 training characters with 1,014 distinct (one more than counted beforehand: the placeholder for unknown characters), 1,142,150 for development, 1,285,622 for the test.

**Both registered decisions fail by their bars, and the third prediction (a failure) holds. Nothing was changed for English. The copy memory carries over and is worth more than in Chinese (0.350 bits per character); the page image is worth almost nothing on English letters (0.003 bits, against a prediction of 0.03). The eye, which had only ever been set on Chinese faces, reads the median upright Latin face at 97.5% of its characters after getting used to the page (95.7% at first sight; raw pixels 52.6%), against a prediction of 98%. Italic faces are read worse than their upright partners in all four pairs, as predicted: the eye has nothing for slant.**

## Language

| System | Test bits per character |
|---|---|
| Counts of orders one to four | 2.512 |
| Count system (with page cache and page copying) | 2.505 |
| with the page image (E34) | 2.503 |
| with the copy memory (E31) | 2.155 |
| with both | **2.153** |

* **Copy memory: 0.350 bits.** Predicted at least 0.20: holds. An English word is longer than the four characters the counts see, so whole words and phrases are recovered by copying.
* **Page image: 0.003 bits.** Predicted at least 0.03: **fails**. The page image is built from which signs occur far back on the page. A Chinese character carries meaning and so says what the page is about; an English letter does not. The image would have to be made of words, which this test did not do.
* Prediction 1 required both: **fails**. The memories carry over in part.
* Cost: 1,285 CPU-seconds for both builds and all five scores; no gradient step.

## Reading

Pages are the first 512 windows of the test text (32,768 characters), each character drawn in the face, one per cell. The canonical example of every character is Noto Sans CJK Regular. "Eye alone" weighs each character by how often it occurs on the page.

| Face | Characters in the face | Raw pixels | Eye alone | With context, first reading | After getting used to the page |
|---|---|---|---|---|---|
| DejaVu Sans | 495 | 81.5% | 86.0% | 97.0% | 97.1% |
| DejaVu Serif | 435 | 39.4% | 81.9% | 97.5% | 97.4% |
| DejaVu Sans Mono | 451 | 66.6% | 79.6% | 95.3% | 96.8% |
| FreeSans | 508 | 56.5% | 90.9% | 95.7% | 97.5% |
| FreeSerif | 566 | 37.8% | 54.1% | 91.5% | 99.3% |
| FreeMono | 514 | 52.6% | 70.3% | 88.5% | 96.1% |
| Caladea | 226 | 48.8% | 65.7% | 97.7% | 98.9% |
| Carlito | 379 | 67.7% | 87.7% | 99.2% | 99.4% |
| GFS Baskerville (Greek face; 5% of the page) | 93 | 44.6% | 83.0% | 94.7% | 100.0% |
| Inter | 376 | 77.5% | 92.1% | 95.8% | 97.5% |
| Inter Bold | 376 | 78.3% | 85.9% | 94.8% | 97.5% |
| JetBrains Mono | 330 | 44.1% | 64.7% | 83.4% | 90.5% |
| Latin Modern Roman | 269 | 34.9% | 86.2% | 98.0% | 98.8% |
| **Median of 13 upright faces** | | 52.6% | 83.0% | 95.7% | **97.5%** |
| Caladea Italic | 223 | 7.5% | 45.4% | 81.7% | 88.0% |
| Carlito Italic | 379 | 39.1% | 78.2% | 91.2% | 98.8% |
| Inter Italic | 376 | 57.8% | 60.7% | 79.5% | 84.7% |
| Latin Modern Roman Italic | 269 | 8.7% | 15.0% | 50.7% | 61.2% |

* **Prediction 2** (median upright face at 98% or more after getting used to the page): **fails**, 97.5%. Five of the thirteen reach 98%. GFS Baskerville has almost no Latin letters, so its page is digits and punctuation; without it the median is unchanged (97.5%).
* **Prediction 3** (italics read worse than their upright partners): **holds** in all four pairs. Carlito Italic recovers to 98.8% once the reader is used to the page; Latin Modern Roman Italic, whose letters are drawn differently and slanted more, stays at 61.2%.
* Getting used to the page helps 16 of the 17 faces (DejaVu Serif loses 0.1 point). The largest gains are where the first reading is worst: FreeSerif 91.5% to 99.3%, FreeMono 88.5% to 96.1%.
* The reading half took under two minutes for all 17 faces.

## Decisions

* **The memories carry over: no** by the registered rule (the page image fails its half). The copy memory does.
* **The eye carries over: no** by the registered bar, at 97.5% against 98%.

## What this shows

* Nothing in the model is tied to Chinese. The same counts, copy memory and eye, with every setting as it was, learn English at 2.15 bits per character from 11 million characters and read 13 Latin faces they were never set on at a median of 97.5%.
* The eye alone names fewer English letters (83%) than Chinese characters (94%), although English has 20 times fewer. Each letter was drawn alone in the middle of its cell, so what tells `o` from `O`, a comma from an apostrophe, or `l` from `I` (how large the sign is and where it sits on the line) was mostly thrown away, and the cumulative-ink frame stretches thin letters to the same shape. Context puts most of it back. In a line of text the line itself gives the frame; that is a later test.
* Slant is the clear gap. The frame takes out position, size and the stretch of each axis, and nothing else. [E48](page_slant_protocol.md) adds the one missing number, found from the page itself.
* The page image needs signs that carry meaning. For an alphabet those are words.
