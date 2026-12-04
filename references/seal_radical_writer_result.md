# What the radical of a seal character tells a reader about its meaning

A reader trained on 5,626 photographed headwords identified Xu Shen’s radical on 803 of 1,386 held headwords. It returned the recorded short definition on 55, compared with 28 for a weighted vote among photographed training neighbours. Two masked model readers credited five of 48 free definitions. The weighted vote earned three. The differences fell short of the registered criterion on both splits. All 1,386 clauses chosen by the writer had appeared in training. [Study design](seal_radical_writer_protocol.md) · [Scores, paired intervals and ballots](seal_radical_assessment_result.md)

| From the photograph | Development | Test |
|---|---:|---:|
| Attested radical ranked first | 398/679 | 405/707 |
| Exact opening, radical writer | 22/679 | 33/707 |
| Exact opening, weighted neighbours | 13/679 | 15/707 |
| Exact opening, nearest neighbour | 6/679 | 4/707 |
| Exact opening, most frequent training clause | 5/679 | 5/707 |
| Whole meaning, radical writer | 3/24 | 2/24 |
| Whole meaning, weighted neighbours | 1/24 | 2/24 |
| Whole meaning, nearest neighbour | 1/24 | 0/24 |
| Whole meaning, most frequent training clause | 0/24 | 0/24 |

The 48 review families were selected before fitting and excluded the earlier Qwen panel. The 679 and 707 whole-split images had been used in previous dictionary studies. The new reader used training-family witnesses exclusively. The older open-gallery reader had separately labelled exemplars of many held headwords. Its published 29/48 whole score and 8B comparison belong to their original images and access conditions. [Panel reservation](evidence/seal_radical_assessment/reservation.json) · [Earlier gallery and 8B comparison](seal_lexical_meaning_result.md)

For **刌** the writer read the knife radical 刀 and returned **斷也**, “to sever.” The edition has **切也**, “to cut.” Both readers credited the synonym. Both neighbour controls returned **斷耳也**, adding an unsupported restriction to cutting an ear. On **䢉** the edition has **耕也**, “to till.” The writer predicted the grass radical and answered **艸也**, “grass.” These are the first development gain over direct voting and the first development miss in reserved order. On test, **櫅** received the edition’s **木也**. [Original 刌 photograph](evidence/seal_radical_assessment/specimens/e26eeaea4833e6aae4ef92acd6fcd76e1ed2a2224c1a6bb8d24acb7cd2913fd9.jpg) · [Actual 斷也 strip](evidence/seal_radical_assessment/specimens/305e84b6d25be11bb8cc597cca063a2e099d4a78a4bfeaa445c27e74dbb8da10.png) · [Full judgments](evidence/seal_radical_assessment/judgments.jsonl.gz)

## Learning and execution

The image estimator combines a learned 96-coordinate representation with stroke occupancy and directions from the full glyph and four overlapping regions. Its classifier and optical neighbours supply probabilities for 474 attested radical headings. The language model counts the training openings associated with each heading. When a radical occurs in its own opening, a template can substitute another radical in that position. The final 也 is literal. Multiple routes can spell the same clause. The reader adds their probabilities before choosing its output and renders the answer in 32-pixel transcription cells. The original photographs and the generated modern-type strips retain separate provenance. [Image estimator](../models/seal_radical_eye/README.md) · [Empirical writer and commands](../models/seal_radical_writer/README.md) · [Output glyphs](../models/seal_gloss_ink/README.md)

Four scoped Lean results establish normalization, the exact sum over identical wordings and a bound for finding the maximum. Independent integer arithmetic agreed on all 5,580,000 output masses for the first 16 training photographs, including every tied winner. The model could express 348,750 wordings. Of the held reference wordings absent from training, 73 became reachable by substitution. None won. The gold wording lay outside the model's entire support on 878/1,386 cases. Even supplying the attested radical to the fitted table gave only 78 exact openings, with a fitted heading available on 1,354 cases. [Proof and numerical checks](seal_radical_mass_audit.md) · [Support, likelihood and oracle results](seal_radical_support_result.md)

The estimator’s CPU fit took 13.45 seconds and reused a previously fitted visual encoder. The clause fit took 1.26 seconds through table construction and serialization. Restoring the four-arm reader took 1.19 seconds in the release process. Reading and rendering all four outputs took 12.56 seconds summed across the 1,386 JPEGs on one CPU core. Eight fresh public command invocations reproduced both splits’ first examples. The project files loaded by the deployed reader totaled 6,214,651 bytes. A matched whole-system training-energy or 8B free-definition speedup has yet to be measured for this task. [Fit](../models/seal_radical_writer/fit.json) · [Full request clocks](evidence/seal_radical_reading/cost.json) · [Independent deployment replay](evidence/seal_radical_cli/README.md)

## Reading with two supplied meanings

Given two seal photographs and their two dictionary openings in arbitrary order, the reader can compare the two possible assignments. It scores each wording under each image, then multiplies the two probabilities for each assignment. A source-independent prior always ties because exchanging the two images leaves the product unchanged. Pairing consecutive sources in a registered hash order kept reference wording out of selection. [Choice protocol](seal_radical_choice_protocol.md) · [Public command](../scripts/choose_seal_meaning.py)

| Outcome on source-selected pairs | Development | Test |
|---|---:|---:|
| Correct / tied / wrong | 40 / 295 / 4 | 41 / 307 / 5 |
| Fraction correct with half credit per tie | 55.3% | 55.1% |
| 95% bootstrap interval | 53.5–57.2% | 53.3–56.9% |
| Both definitions had positive probability | 44/339 | 46/353 |

The visual probabilities resolved 90 of 692 pairs and assigned 81 correctly. Every tie in this pairing had at least one unsupported opening. On a second pairing formed *after* restricting to supported sources, the model gave 95 correct, one tie and 25 incorrect assignments on development, and 111, one and 21 on test. The control with 32 weighted neighbours tied on 690 of the original 692 pairs. In the first supported test success the model assigned **木根也** (“a tree root”) to **枵** and **温器也** (“a warming vessel”) to **鋞**. This task supplied both candidate clauses. The free writer had to choose among its entire vocabulary. [All pair decisions and candidate probabilities](evidence/seal_radical_choice/pairs.jsonl.gz) · [Intervals, support and controls](evidence/seal_radical_choice/result.json)

Within each historical radical, multiple headwords have different openings. Choosing the empirically most frequent wording for each attested radical, even using the evaluation answers to choose it, could recover at most 200/679 development and 206/707 test wordings. A reader that retains the full image can distinguish heads assigned to the same radical. The next source qualification examines whether an independently addressable usage quotation can supply that missing evidence. [Anonymous count tables](evidence/seal_radical_ceiling/counts.json) · [Claude’s formal account of meaning and information](../formal/ilm_theory/IlmTheory/Layers.lean)
