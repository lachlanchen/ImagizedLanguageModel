# Imagized Language Model: article, proofs, dataset, model and results in one bundle

Built 30 November 2026 from branch `claude/repo-review-o8tuzn`.

| Folder | What it is | Start with |
|---|---|---|
| `1_article_nature/` | The research article in Nature layout: LaTeX source, PDF, figures. Numbers and figures are generated from the frozen result files. | `article.pdf` |
| `2_theory_paper/` | The long theory paper: every theorem with its test (29 pages). | `ilm_theory.pdf` |
| `3_interactive_page/` | The interactive theory page with the new section on one sign across eras. | `python3 -m http.server` in the folder, then open `index.html` |
| `4_proofs_lean/` | 148 results in Lean 4.12 with Mathlib, none with an unproved step; the axiom audit of 110 of them. | `IlmTheory/*.lean`, `ilm_theory_axioms.txt` |
| `5_results/` | Every test's protocol (written before its code) and result, with the frozen evidence files. | `references/*_result.md` |
| `6_code/` | The package `ilm`, the test and dataset scripts, the unit tests. | `ilm/reader.py`, `scripts/etym/` |
| `7_model/` | The working Chinese count reader (18 MB) and the two cross-era encoders. | `reader_zh/README.md` |
| `8_dataset_ilm_etym/` | ILM-Etym 0.1.0: 28,274 Chinese characters with etymology, 333,323 historical glyph images in six stages, the oracle-bone corpus, English morphology and ancestry, Egyptian and Sumerian tables. `private/` holds the three parsed books; it is for your own use and is not in the public repository. | `README.md` |

## What was found

| Question | Result |
|---|---|
| Can a learner with no gradient step compete? | Counts, a page cache and exact-match copying reach 5.860 bits per Chinese character in 77 CPU-seconds. A small transformer is at 6.885 after two passes and 9,055 CPU-seconds; at that quality the count memory needs about 3,000 times less computation. The ratio falls as the quality demanded rises. |
| What does more text buy? | A power law fixed in advance predicted the count memory at 2, 4 and 8 times the text to within 0.06 bits. Halving the excess loss costs about 15 times the text. With 67 million characters the count system scores 5.270 bits. |
| Does shape beat a table? | Not overall after one pass (8.99 against 7.67 bits). On characters never seen it gives 14.7 against 34.5 bits. |
| Does shape carry sound? | Yes: 4.87 bits of the Mandarin syllable, 60 % of its uncertainty. Not more sharply for older stages, against the prediction. |
| Can one sign be followed across eras? | An encoder matches unseen seal characters to their modern form 11.5 % of the time among 5,400 (raw pixels 0.4 %). The six historical stages sort into their historical order from shape alone. |
| Can an old page be read? | Shape alone reads 3 % of a seal page, context alone 3 %, both together 22 %. The page is still 3.3 bits per character worse than its modern form; the 1-bit bar failed. |
| Do radical classes help a count learner? | By 0.003 bits: real by the registered rule, too small to matter. |
| Does a neural correction on the count system help? | Not with a table lexicon after 1,024 updates (5.8605 against 5.8601). The pixel version is still running. |

Failed predictions are kept in the ledger at the end of the article.

## Run the model

```
cd 6_code
python3 -m ilm.reader write --model ../7_model/reader_zh --prompt "中國歷史上" --chars 120 --png page.png
python3 -m ilm.reader read  --model ../7_model/reader_zh --image page.png --chars 120 --png next.png
python3 -m ilm.reader build --text any_utf8_text.txt --out my_reader      # any script
```

Needs Python 3 with numpy and Pillow, and the Noto Sans CJK font for page images.

## Not in the bundle

* Raw training text and the EVOBC image archive (5 GB); the scripts fetch them from pinned sources.
* Richard Sears' collection (hanziyuan.net): the site asks not to be crawled, so it was not fetched.
* Your two scanned books, which exceed the Drive connector's 10 MB limit and have no text layer.
* Tests still running when the bundle was made: the pixel correction on the count system, the ten-pass transformer, and the decipherment-style reading test (E24).
