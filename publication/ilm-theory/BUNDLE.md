# Imagized Language Model: papers, proofs, model, dataset and results in one bundle

Built 30 November 2026 from branch `claude/repo-review-o8tuzn` of `lachlanchen/ImagizedLanguageModel`.

| Folder | What it is | Start with |
|---|---|---|
| `0_plain_language_paper/` | **Reading by looking**: the work explained for a reader with no background, with pictures and plain numbers (12 pages). | `reading_by_looking.pdf` |
| `1_article_nature/` | The research article in Nature layout: LaTeX source, PDF, figures. Every number and figure is generated from the frozen result files. | `article.pdf` |
| `2_theory_paper/` | The long theory paper: every theorem with its test (39 pages). | `ilm_theory.pdf` |
| `3_interactive_page/` | The interactive theory page. | `python3 -m http.server` in the folder, then open `index.html` |
| `4_proofs_lean/` | 307 results in Lean 4.12 with Mathlib, none with an unproved step; the axiom audit of 268 of them. | `IlmTheory/*.lean`, `ilm_theory_axioms.txt` |
| `5_results/` | Every test's protocol (committed before its code) and result, with the frozen evidence files. Failed predictions are kept. | `references/*_result.md` |
| `6_code/` | The package `ilm` (the reader, the eye, the copy memory), the test and dataset scripts, the unit tests. | `ilm/reader.py`, `ilm/eye.py` |
| `7_model/` | The working Chinese reader (53 MB: counts, page image and copy memory; 5.406 bits per character), the English reader built by the same program (4 MB; 2.155 bits per character), the eye's stored examples for handwriting and six old scripts (24 MB), and the small trained layers used as comparisons. | `reader_zh/README.md` |
| `8_dataset_ilm_etym/` | ILM-Etym 0.1.0: 28,274 Chinese characters with etymology, 333,323 historical glyph images in six stages, the oracle-bone corpus, English morphology and ancestry, Egyptian and Sumerian tables. `private/` holds the three parsed books; it is for your own use and is not in the public repository. | `README.md` |

## What the model is

It reads a page as an image and predicts what comes next, with no gradient training in its main path.

1. **An eye with nothing to train** (`ilm/eye.py`). Position measured in ink (unchanged by any monotone stretch of the page), stroke directions (unchanged by ink weight), a little blur. One printed example per character. A hand or an old script is learned by storing the mean of what the eye saw in a few examples.
2. **Sense.** The eye offers 16 candidates per cell; the reader picks the one that fits both shape and what it has read.
3. **The page decides** (`ilm/settle.py`). Every distinct picture on the page is then given the sign the whole page supports: from the text on both sides of each occurrence, each distinct context once, any sign allowed, no two forms the same sign, and a second reading kept only if the page becomes more probable. A form the reader has never seen is read from where it stands.
4. **Four memories built by counting:** what follows three characters; what the page has said; where the last words were seen in the training text and what followed; and one image of what the page is about.

## What was found

| Question | Result |
|---|---|
| Can a learner with no gradient step compete? | Counts, a page cache and page copying: 5.860 bits per Chinese character in 77 CPU-seconds. A small transformer is at 6.885 after 9,055 CPU-seconds; at that quality the counting model needs about 3,000 times less computation. The ratio falls as the quality demanded rises. |
| Copying from the training text | Gains 0.099, 0.143, 0.173, 0.203 bits at 2²³ to 2²⁶ characters (predicted in advance to keep growing): 5.067 bits at 2²⁶. |
| The page as one image | Tilting the counts by a 64×64 image of the page gains 0.117 bits at 2²³ characters and grows with text; with shuffled images it loses 0.116. With the copy memory: 5.658 bits (the two gains add, 93%). |
| An eye with nothing to train | Names 93.7% of the characters of an unseen serif face (raw pixels 74.8%). On 47 typefaces never scored before, with context: 94.1% of tokens at the median (raw pixels 38%). Display faces made of outlines or blocks and running script are not read. Several registered bars were missed and are reported. |
| Getting used to a page | Each form on a page is decided once from all its occurrences, each contributing how much more probable a sign is there than on the page in general. 57 of 58 typefaces read better; median 94.1% → 97.0%, fresh faces 95.7% → 98.3%. Two earlier rules (adding probabilities; dividing by book frequency) failed first, for reasons that are now theorems. |
| **Letting the page decide (E49)** | On 38 Latin typefaces never seen, with predictions fixed first: upright text 99.07% → 99.95% of characters, italics 85.5% → 99.95%, handwriting-like, typewriter, blackletter and display faces 78.7% → 99.94% (a connected cursive: 19% at first sight, 99.8% after). On 11 Chinese faces: 96.5% → 99.61%. Nothing trained, no example of the face. Three of five predictions failed and are reported: the slant alone, one face falling below its first reading in one arm, and a blackletter we predicted it could not read. |
| **One line is enough (E50)** | On 42 more typefaces never seen, 2,016 pages, no labelled example of any face: from one line of 64 characters a text face is read at 99.3% on average (91% of such pages at 98% or better); from four lines 95% of pages. Handwriting-like, blackletter and display faces: 59% at first sight, a median of 89% from one line and 99.0% from sixteen. All five predictions held. |
| **Handwriting read from print alone (E51)** | With no handwritten example of any kind, on pages where each character the handwriting set has is one handwritten image: 37.2% of handwritten characters at first reading, 91.4% after the page decides (median of ten pages; lowest 83.7%). A form seen once is read 53% of the time, five to eight times 91%. Two side predictions failed (stored examples gave 95.7%, not 97%). |
| Old scripts from modern print (E52) | Pages in which the characters that have an image in one of six ancient stages stand in that stage (19–64% of the page) and the rest in print; the eye, knowing only modern print, reads 4% of the old forms. Working the page out from what is certain (the surest forms first, the rest treated as unknown) and keeping the more probable of two readings: median 61.7% → 83.5%; the stages filling half the page 21–39% → 77–84%. **Failed its registered bars** (85% predicted; one stage 1.6 points lower; stored examples 89.4% against 95%), so it is an option in the tool (`--rule both`) and not the default. Modern sentences with old forms put in, not inscriptions. |
| Copying from twice the text (E36) | With the copy memory over 134 million characters: 4.985 bits per character (predicted at most 5.04). The lead still grows. |
| **Lines that are not cut into cells (E53, E54)** | Given only line images, with letters of their own widths that touch, the model finds the letters and reads them in one search. First attempt (E53, 40 unseen typefaces): 97.9% of an upright page's characters, **missed its bar** (98%; wide and tight faces were cut wrongly). With more places to cut and better word gaps (E54, 46 more unseen typefaces): **99.4%** upright (96% of pages at 95% or better), **99.3%** italic; bars met. Lines drawn clean, baseline known; photographed pages not tested. |
| **A whole page image, at any size (E55)** | One image per page, 24 lines at 18, 28, 36 or 48 pixels, 36 more unseen typefaces; the model finds the lines and the size of the letters itself: 98.7%, 99.5%, 99.7%, 99.7% of characters (medians). All three predictions held. `python3 -m ilm.reader read --model 7_model/reader_en --image page.png --lines`. Clean, level pages; photographs not tested. |
| **A page as a camera gives it (E56)** | A program turns, blurs, shades and speckles pages in 50 more unseen typefaces at four strengths; the model measures light, grain and tilt from the page and reads 99.2%, 99.1%, 99.0% and 97.0% of the characters of a typical page (clean to heavy). All seven predictions held. `python3 -m ilm.reader read --model 7_model/reader_en --image photo.png --lines --photo`. No real camera yet. |
| **Layers of signs: words over letters (E57)** | The same count system, unchanged, built over English words (what stands between two gaps) and joined word by word with the letter system: 1.779 bits per character on the test text against 2.155 for letters alone; with meaning images superposed over the page's words 1.769. All five predictions held. `python3 scripts/e57_layers_of_signs.py` rebuilds it in minutes. It predicts; it is not shown to understand. |
| **The layer above the Chinese character (E58)** | Signs found by counting which characters stand together are real words, but joined with the character system they gain 0.021 bits per character, about a twentieth of the English gain: the character already carries meaning. Three of four predictions held. |
| **A language learned from page images alone (E59)** | Given a million characters of English as lines of print in one unseen typeface and no character code, alphabet or word list, the learner finds its own signs (piles of pieces of ink that look alike) and words (the piles between gaps) and reads unseen text at 2.087 (serif) and 2.094 (sans) bits per character, against 2.064 for the same learner given the characters. Four of five predictions held. Clean, level lines in one typeface. `python3 scripts/e59_pixels_only_learner.py 0` |
| **Where we stand against MiniMind, and the method that follows** | `5_results/minimind_baseline_first_scores.md`: MiniMind's 26M model scores 2.34 bits per character on its own text, our count model 4.51. `5_results/first_principles_of_efficient_language_learning.md`: the problem reasoned from the ground up; a trained network and a one-pass memory are complementary (6.05 and 5.48 join to 4.88 on new text with no training step). |
| **Many counted views, mixed by units that learn while they read (E64)** | `ilm/mixer.py`, `5_results/view_mixer_result.md`. One pass, nothing propagated backward. English 1.529 bits per character in 92 CPU-seconds (count system 1.769; the compressor zpaq 1.567); Chinese Wikipedia 5.316 (5.405; 5.626); MiniMind's text 3.808 (4.508; 4.055). A code built from glyph shapes alone gives 78% of what a code by company gives. Still 1.47 behind MiniMind on its own text; joined validly it adds 0.057 (0.10 predicted). Eight of ten predictions held; two corrections found after the run are described in the result. `python3 -m ilm.mixer learn TEXT --out DIR`, then `score` or `write`. |
| **Network plus memory (E60, E62); the test that needs a GPU (E61)** | E60: MiniMind unchanged and a one-pass memory, joined, read new text 0.73 bits per character below the network (bar 0.8: fails by its rule). E62: one unit that learns while it reads joins them at 4.593 against 4.666 (all predictions held). E61 is registered and packaged in `6_code/scripts/gpu` for one consumer card. |
| **Where a sentence stands, found by the learner (E67)** | MiniMind's lead is mostly on commas, full stops, closers and function words. The learner finds for itself which signs to keep track of (it picks the full stop, the comma, the line end, discourse openers) and views over those marks gain 0.083, 0.060 and 0.026 bits per character in three tests (given by hand: 0.115, 0.084, 0.059). Five of seven predictions held. `ilm/structure.py`, `5_results/sentence_structure_result.md` |
| **Four characters per position (E63)** | A reader that takes a 32×128 patch of four glyphs per position reads at 9.033 bits per character against 8.985 for one glyph per position, with a quarter of the body positions (two per position: 8.786). `5_results/four_characters_per_position_result.md` |
| **Cuneiform: glyphs against a table (E13, part 2)** | The glyph lexicon beats the table on unseen signs (by 22 bits, 6 targets) and rare signs (by 6.9, 48 targets), finds sign families at 54.8% against a base rate of 7.4%, and is worse on signs seen 10 to 999 times. The count memory matches the cuneiform transformer with 58,800 times less computation. |
| **The same memory used better (E68)** | A context's unbranched tail kept in one cell (the same counts, proved) and more of the memory for short contexts: half of E65's memory is as good as all of it; all of it is 0.100 bits per token better and 24% faster (2 of 5 predictions held; `references/memory_used_better_result.md`). |
| **The meaning of a passage superposed (E69)** | Each content sign of the passage says what has followed passages in which it stood; what they say is added in the exponent (proved exact for independent signs). Measured on signs 2²⁵ to 2²⁶ of MiniMind's text: −0.054 bits per token, −0.025 per character, −0.184 with the memory used better; steady, but two to three times less than development predicted (2 of 5 predictions held; `references/passage_superposed_result.md`). |
| **The learner over all of the baseline's text (E65)** | One pass over all 488 million characters of MiniMind's pretraining text in 4.3 CPU-hours on one core: the held-back slice at 3.162 bits per character (3.808 after 2%), MiniMind 2.335. Joined with MiniMind, the token learner lowers its loss by 0.146 bits per character. More text stopped paying at the learner's table size; 4 of 5 predictions held (`references/view_mixer_at_scale_result.md`). |
| **A transformer given ten passes (E11b)** | On Chinese Wikipedia a two-million-parameter transformer with ten scheduled passes ends at 6.088 bits per character after 121,392 CPU-seconds of training and does not reach the count memory (6.078 in 13.9 CPU-seconds). By the protocol: more than 950 times the memory's cost; in CPU-seconds more than 8,765 times. A bound for this network and schedule (`references/zh_long_transformer_result.md`). |
| The same model on English (E47) | Nothing changed: 2.155 bits per character from 11 million characters (copy memory worth 0.350 bits; the page image 0.003, a failed prediction); 13 upright Latin faces read at 97.5% with the earlier rule (bar 98%). |
| Learning a hand or an old script without training | From one stored mean per character: 80% of real handwritten characters (a trained network: 57%), 58% of oracle-bone characters (network: 2.5%), 54% bronze, 49% seal. 320 CPU-seconds against 7,978 of training. |
| Meaning as an image | Characters of one kind have similar images; good and bad are separated with an area under the curve of 0.99; the sum of two characters' images predicts the word's (3.9% exact among 4,817, against 2.4%; predicted sizes not reached). |
| Does shape beat a table? | Not on average after one pass. On characters never seen it wins by a wide margin, also inside the hybrid (2.4 bits). |
| One sign across eras | The six historical stages sort into their historical order from shape alone; an old page read as a cipher: 44% of a seal page. |

Failed predictions are in the ledger at the end of the article and in each result file.

## Run the model

```
cd 6_code
python3 -m ilm.reader write --model ../7_model/reader_zh --prompt "中國歷史上" --chars 120 --png page.png
python3 -m ilm.reader read  --model ../7_model/reader_zh --image page.png --chars 120 --png next.png   # any typeface: the eye is the default
python3 -m ilm.reader read  --model ../7_model/reader_zh --memory ../7_model/eye_memory_zh --image handwritten.png  # handwriting, old scripts
python3 -m ilm.reader read  --model ../7_model/reader_en --image english_page.png --cols 40          # English, any typeface, one letter per 32-pixel cell
python3 -m ilm.reader build --text any_utf8_text.txt --page-image --copy --out my_reader             # any script
```

Needs Python 3 with numpy, Pillow and PyTorch (for the eye's convolutions), and the Noto Sans CJK font for page images.

## Not in the bundle

* Raw training text, the EVOBC image archive (5 GB), the handwriting set and the extra typefaces; the scripts fetch them from pinned sources with their licences.
* Richard Sears' collection (hanziyuan.net): the site asks not to be crawled, so it was not fetched.
* Your two scanned books, which exceed the Drive connector's 10 MB limit and have no text layer.
* Still running when the bundle was made: the ten-pass transformer and the last queued trainers.
