# Predicting printed glyphs on dictionary and book material

A one-pass count learner with contextual fields used **2.0702 bits per printed glyph** on 321,136 eligible dictionary positions and **2.0165** on 348,406 eligible positions from five books. The corresponding frozen recurrent endpoints scored 2.5045 and 2.4105. All received the actual previous glyphs at scoring time. The count model received equality of rendered cells and their ordering in the strict visual conditions. Its data preparation rendered clean text in one font. Page segmentation, handwriting, open-ended explanation and training cost at matched LLM quality are separate measurements.

| Training and frozen evaluation | Positions | Count-only arm | With learned context field |
|---|---:|---:|---:|
| Dictionary, native bitmap with Latin metadata | 321,136 | 2.1177 | 2.0535 |
| Dictionary, native bitmap alone | 321,136 | 2.1369 | 2.0702 |
| Five books, original transcription mask | 348,396 | 2.0245 | 1.9923 |
| Five books, transcription predictor on corrected optical mask | 348,406 | 2.0247 | 1.9925 |
| Five books, centred bitmap alone on corrected optical mask | 348,406 | 2.0510 | 2.0165 |

The dictionary bitmap comparator as originally specified still informed the word views which transcribed letters were Latin and which shared a lowercase form. Removing that side information cost 0.0167 frozen bits per glyph for the learned-field arm. The dictionary's 7,962 training code points rendered as 7,957 distinct shapes. Eighty of the scored positions had more than one training spelling for the same pixels. Dividing bitmap probability uniformly among all training aliases adds 0.000249 bits per eligible position. The resulting lifted dictionary score is approximately 2.07045. This correction depends only on the known training alphabet and the evaluation counts. A better allocation among aliases is possible. [Registered control](dictionary_bitmap_control_protocol.md) · [Full counts, wall time, file hashes and checks](evidence/dictionary_stream_v1/book_bitmap_control.json) · [Lean proof for probability conservation and exact code length](../formal/span_list/PrintedAliasScore.lean)

The five-book command initially missed ten events. The adapted neural model scored any centred bitmap present in its saved output bank. The text comparator instead matched code points. Six bullets in the root dictionary and four in the affix dictionary rendered like a scored middle dot. Correcting only the mask recovered all ten and lost no others. Among the 511 distinct bank shapes, 24 were absent from five-book training. Three eligible held positions carried such a shape. Assigning the escape mass uniformly among those 24 shapes and one residual escape adds 0.000040 bits per eligible glyph. The strict native result on exact surfaces is approximately **2.01654**. The initial centred run encountered a character present only as first context in held windows and exited before fitting. Including that context in raster preparation resolved it. Both original and corrected masks and their endpoints are retained. [Native-mask protocol](five_book_optical_mask_protocol.md) · [Per-source alias recount](evidence/word_graph_v1/optical_mask_aliases.json) · [Original run](evidence/word_graph_v1/mixer_comparator.json) · [Corrected native run](evidence/word_graph_v1/mixer_bank_pixel.json)

## Which sources benefit?

| Dictionary source | Scored positions | Strict bitmap count + field | Recurrent |
|---|---:|---:|---:|
| Ayto, Word Origins | 175,256 | 1.7315 | 2.1556 |
| English Wiktionary | 80,227 | 1.9019 | 2.3497 |
| Shuowen | 2,860 | 2.9121 | 2.0967 |
| Jin affix dictionary | 29,828 | 2.9717 | 3.4984 |
| Jin root dictionary | 27,603 | 3.2874 | 3.7667 |
| Oracle-script dictionary | 5,362 | 3.9312 | 4.4155 |

The pooled improvement is dominated by English material. Shuowen includes just 2,860 eligible held positions and favors the recurrent predictor. Per-source results on both dictionary splits and sequentially adapting evaluations are available with their fixed endpoints. Each timing below includes an entire two-arm process, including preparation and both evaluation modes. The strict dictionary run took 115.52 seconds on one CPU core and the strict five-book run took 110.10 seconds. These are measured costs for next-glyph prediction in these corpora; the recurrent models use an inherited visual encoder. [Dictionary bitmap results](evidence/dictionary_stream_v1/mixer_comparator_ink_only.json) · [Recurrent dictionary endpoint](evidence/dictionary_stream_v1/fit.json) · [Five-book recurrent endpoint](evidence/word_graph_v1/language.json)
