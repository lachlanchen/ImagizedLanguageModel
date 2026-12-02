# Reading parts of words and Chinese characters from print

A reader trained on the reference shelf wrote the attested phonetic component for **419 of 567** unseen Chinese characters in the supervised training face and the recorded suffix for **11,705 of 11,878** English words from held base families. Naturally spaced headwords were harder. A separately trained optical front end raised recovery of the book's final segment from **0 to 60 of 71** on Jin dictionary images, with the same final part classifier. [Article and raw figure](../publication/ilm-nature/manuscript.pdf) · [Use the trained model](../models/dictionary_parts/) · [Book-by-book data](../datasets/ilm_etym/pictured_parts/)

## From a field of parts to a visual test

The field-of-parts theorem rewrites a weighted sum over signs as a sum over the contributions of their constituent parts. The Lean proof assumes additive constituent vectors. It makes no prediction about the accuracy of a learned recognizer. In the related MiniMind experiments, widening learned context vectors improved prediction on the token stream. Starting character vectors from glyph pictures had previously failed to improve that baseline. Here a convolutional encoder learns local ink features, pools them over a spatial grid and uses an explicit dictionary target. Each chosen part is emitted using a supplied shape. [Lean proof](../formal/ilm_theory/IlmTheory/Field.lean) · [Wider-vector result](wider_vectors_result.md) · [Registered visual comparison](pictured_dictionary_parts_protocol.md)

The English dataset contains exactly concatenating base–suffix pairs, with whole base families held out. The Chinese dataset contains singly attributed Shuowen phonetic components, with whole headwords held out. Only labels with at least eight distinct training headwords were eligible. The supplied relation and label inventory constrain the problem. Neither accurate part naming nor visually clean output establishes sentence understanding. [Public rows and provenance](../datasets/ilm_etym/pictured_parts/)

## Do the private books help?

| Printed heads | Eligible | Supervised only | Book reconstruction first | Baseline |
|---|---:|---:|---:|---:|
| English, original sans | 11,878 | 11,684 | 11,705 | 10,996 longest suffix |
| English, serif | 11,878 | 8,587 | 7,511 | 10,996 longest suffix |
| Chinese, original sans | 567 | 397 | 419 | 313 nearest training image |
| Chinese, serif | 567 | 236 | 258 | 256 nearest training image |

The longest-suffix comparator receives the correct spelling. Nearest-image retrieval uses only the printed pixels. The book-only warm-up sampled eight print volumes and the oracle EPUB, with exact image deduplication and balanced source sampling. Each supervised fit then used the same final 30-epoch schedule. In original-face Chinese the gain was 3.88 percentage points (paired 95% interval, 1.59–6.17). In serif English the change was −9.06 points (−9.80 to −8.28). Visual warm-up improved some conditions and hurt others. The supervised-only fit is the control without possible exposure to unlabeled private test shapes. [Training receipt](evidence/dictionary_parts_v1/fit.json) · [Exact and macro results](evidence/dictionary_parts_v1/scores.json) · [Frozen source, target and model PNGs](../publication/ilm-nature/evidence/dictionary_part_answers.zip)

## Does training in a second face transfer?

In a matched eight-epoch continuation, a second training face raised exact recovery on a further English typeface from 5,214 to 6,649/11,878 (paired gain 11.32–12.90 percentage points). On a further Chinese typeface it raised recovery from 22 to 63/502 (5.38–10.96 points). Sixty-five otherwise eligible Chinese headwords were absent from that transfer font. Original-face accuracy changed by −0.13 points in English and −1.94 in Chinese. Both languages met the prespecified transfer rule. The absolute Chinese transfer score was 12.5%. Figure 1 shows the first correct and first incorrect result in each language in this transfer condition. [Protocol](dictionary_typefaces_protocol.md) · [Fit and score receipts](evidence/dictionary_parts_v1/adaptation.json) · [Every original answer](../publication/ilm-nature/evidence/dictionary_typeface_answers.zip)

## What happens with actual book images?

Seventy-one printed Jin headwords had an exact page-linked morpheme segmentation, a final part in the public learned inventory, and an unseen spelling and residual base. An external OCR check established the headword crop for this diagnostic. The two-face classifier wrote zero correct final segments directly and two when source letters were placed on a fixed grid using OCR boxes. The failure motivated a convolutional and recurrent optical sequence reader trained on 8,717 real word crops (5,857 distinct spellings) plus 10,000 synthetic training spellings. The held headwords were excluded from optical supervision. The final interface reads the pixels without an external OCR service. [Original scan comparison](evidence/dictionary_parts_v1/private_scan.json) · [Registered intervention](dictionary_scan_reader_protocol.md)

| Source and task | Cases | Exact optical spelling | Correct written part | Direct part classifier | Part with supplied spelling |
|---|---:|---:|---:|---:|---:|
| Additional held Jin words | 1,538 | 1,485 | — | — | — |
| Earlier Jin segment probes | 71 | 66 | 60 | 0 | 65 |
| Physical PDF word crops in *Word Origins* | 24 | 24 | 21 | 0 | 21 |

The Jin part probes were reused after their failure. The 1,538 fresh spellings were split by headword, and all 24 Word Origins spellings were reserved before supervised optical training. The latter were identified in actual PDF spans and had eligible public part labels. The private shelf contains imagery from all three editions, including at pretraining time. The English interface takes a cropped word. Its optical sequence reader uses discrete letter identities internally and cannot recover unseen historical shapes. A CPU replay checked all 71 spellings and all 71 final answer images against the saved evaluation, including a normal CLI invocation. [Final weights and scores](evidence/dictionary_parts_v1/scan_reader.json) · [Replay](evidence/dictionary_parts_v1/scan_replay.json)

The scan fit finished its 40 epochs and saved weights and item predictions. Its initial report writer failed on a NumPy integer during JSON serialization. The final receipt recounts the preserved predictions and records the missing elapsed time and peak allocation. The resource-ceiling check completed before the weights were written. The two primary 30-epoch fits took 24.5 and 36.9 seconds in their measured fit regions on a single RTX 4090 D; the longer time includes reading the warm-up image bank. These timings exclude book preparation. They do not establish efficiency at matched general-language quality.

The reference shelf and historical training sets remain useful for a separate question: whether an image of a dictionary entry lets a writer correctly explain a word whose history cannot be recovered from its printed shape. This lexical experiment does not answer it.
