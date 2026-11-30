# E47: the same model on another script (registered protocol)

Registered 30 November 2026, before any code for this test was written. Counted beforehand: the size of the text and its number of distinct characters.

## Question

Every test of the counting memories and of the eye so far was on Chinese. Nothing in either was made for Chinese. Does the same model, with no setting changed, learn and read English?

## Material

* **Text:** WikiText-2, raw (Salesforce/wikitext on Hugging Face, pinned by hash in `data/en/sources.json`; Wikipedia text, CC BY-SA): 10.9 million training characters with 1,013 distinct, 1.14 million for development, 1.29 million for the test. Characters, not words.
* **Typefaces, never used here:** the Latin faces installed on the machine, fixed by this list: DejaVu Sans, DejaVu Serif, DejaVu Sans Mono, FreeSans, FreeSerif, FreeMono, Caladea, Caladea Italic, Carlito, Carlito Italic, GFS Baskerville, Inter, Inter Italic, Inter Bold, JetBrains Mono, Latin Modern Roman, Latin Modern Roman Italic. A face is used if its file loads.
* **Canonical form:** Noto Sans CJK Regular, the face the reader already draws its cells in.

## What is run, unchanged

1. **Language.** `ilm.reader build` on the training text with the development text for its weights: counts of orders one to four, page cache and page copying, the page image (E34), the copy memory (E31). Bits per character on the test text for the count system alone, with the page image, with the copy memory, and with both.
2. **Reading.** The eye of E40 (design unchanged), one canonical example per character, 16 candidates, the count system as context with the weight chosen on a development page per face as in E40, then three rounds of getting used to the page by the rule of E45. Pages: the first 512 windows of the test text in each face. Share of inked characters read, at the first reading and after.

## Predictions, fixed now

1. The copy memory lowers the test loss by at least 0.20 bits per character and the page image by at least 0.03, each against the system without it. (English words are longer than four characters, so more should come from copying than in Chinese.)
2. After getting used to the page the median upright face is read at 98% of its characters or more.
3. The italic faces are read worse than their upright partners: the eye's description is unchanged by stretching an axis and has nothing for slant. This is predicted as a failure.

## Decision

* **The memories carry over** if prediction 1 holds.
* **The eye carries over** if prediction 2 holds.

## Resources

CPU only, 2 threads, 5 GB. No training by gradient.
