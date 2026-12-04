# Learning to write an English definition from a pictured word family

A count model trained on pictured derivatives, bases, affixes and definitions wrote a complete meaning for 9 of 32 held word families. For *toeless* it wrote “having no toe”. For *ablactation* it described the period of lactation and missed the cessation that defines the derivative. All nine credited answers differed from every complete training definition. Five used a word visible on the source page that had never occurred in the training answers. Two independently masked model readers agreed on all 115 distinct source–answer judgments. [Original images and reference senses](evidence/definition_count_assessment/specimens.json) · [Review protocol and outcomes](definition_count_assessment_result.md) · [Figure 52 in the manuscript](../publication/ilm-nature/manuscript.pdf#page=54)

| Writer input | Development, whole / 16 | Test, whole / 16 |
|---|---:|---:|
| Head, base, affix and ordered base definition | 4 | 5 |
| Same input with base-definition words sorted by shape | 3 | 5 |
| Another family's base definition | 3 | 4 |
| Head, base and affix alone | 4 | 7 |
| Copy the base definition as the reply | 0 | 0 |

The ordered writer earned seven additional partial credits. It stopped naturally on 31/32 requests. All eight replies that reproduced the recipient's complete base definition missed whole credit. The six registered comparisons with the sorted, exchanged and omitted glosses each had a paired lower confidence bound at or below zero. The simpler model that omitted the base definition gave eleven complete answers. The sample represents 32 families from an internal subdivision of previously published training data. Human adjudication remains open. [Family intervals and individual votes](definition_count_assessment_result.md)

## How the words are learned

English Wiktionary, via Kaikki, supplies attested head–base–affix relations. Princeton WordNet 3.0 supplies base and derivative senses. The model reads both requests and answers as rows of glyph cells. It counts successors to up to two previous output actions, conditioned on the pictured affix. A successor can be a stored word, the pictured head or base, or an addressed word of the base definition. If several addresses yield the same word image, their probabilities add. After emission the visible word determines the next state. Under this condition the Lean path-sum theorem justifies multiplying the pooled surface probabilities through EOS. An independent implementation reproduced the probabilities, stopping decisions and output images on 16 training sources. [Method](definition_count_writer_protocol.md) · [Lean theorem](../formal/span_list/GroundedInkLikelihood.lean) · [Numerical replay](definition_count_likelihood_audit.md)

The internal fit used 10,159 definitions on 6,139 requests from 3,541 families. Three models trained in 16.06 seconds on one CPU core. The complete target definitions and connected families were disjoint across training, development and test. Some held targets matched an entire training *base* definition. Removing those targets gave the same conclusions. A separate check of named book evidence in the LKT graph found five supplied English affixes on 121 of the 6,139 requests, below the registered minimum of 12 affixes on 200 requests. Those book entries remain individually addressable. The fitted definition tables use the Wiktionary and WordNet sources. [Source splits and overlaps](definition_count_data_result.md) · [Likelihood sensitivity](evidence/definition_count_loss_recount/result.json) · [Book evidence](derivative_book_affix_dictionary_result.md)

## Reading a supplied definition and writing one freely

With the actual preceding words supplied, the ordered writer predicted 2,201 development and test senses spanning 110,767 character cells including EOS. Giving each family equal weight, original word order saved 0.0093 development and 0.0169 test bits per cell over sorting the same gloss words. Both 95% intervals excluded zero. Supplying the correct family's gloss also helped on both splits. Both intervals against omitting the gloss included zero. [Complete prefix losses](evidence/definition_count_loss/result.json) · [Independent pixel and score recount](evidence/definition_count_loss_recount/result.json)

When given two complete pictured definitions to assign to two different families sharing the same affix, the ordered model was right on 431 of 532 disjoint pairs, tied on three and wrong on 98. Sorting the gloss words gave 434 correct and three ties. Exact word overlap alone gave 388 correct and 61 ties. On the 26 pairs where all four source–definition combinations had zero word overlap, the ordered model gave 14 correct assignments, three ties and nine errors. Assigning two supplied definitions is easier than generating a definition from the source alone. [Paired scores](evidence/definition_count_pairs/result.json) · [Independent recount](evidence/definition_count_loss_recount/pairs.json) · [Runnable example](../models/definition_count_writer/README.md)

Holding the base and its entire gloss fixed removes a prominent clue. Across 212 pairs of related derivatives with distinct affixes and heads, the ordered writer assigned both first senses correctly in 172 pairs, with three ties and 37 errors. Direct word overlap tied on 200 pairs. The model still got 166 of those right. Exchanging only the pictured affixes reduced correct assignment to 36/212. The no-gloss writer scored 171/212 on the genuine pages. For *argument* and *arguer* the model preferred the correct two definitions by 10.49 bits. [Examples and word-level scores](definition_count_same_base_result.md)

## Serving the same answer at lower cost

An index over stored words with equal root counts lets the decoder compare the strongest remaining literal with source copies and context-specific successors. It preserves the original ordering of floating-point additions for competing addresses. Across six alternating warm CPU passes, every recovered page, answer PNG, wording, length and stop agreed with the frozen outputs on all 128 inputs. The headword route includes morphological analysis, a cached base-sense lookup and rendering the input page. [Index and tie checks](definition_count_sparse_result.md) · [Registered timing method](definition_count_serving_protocol.md) · [Every timed pass](evidence/definition_count_serving/result.json)

| Beginning with original PNG bytes | Requests | Dense median (s) | Sparse median (s) | Speedup |
|---|---:|---:|---:|---:|
| Internally reviewed word-family pages | 32 | 1.082 | 0.173 | 6.25× |
| Full-data writer, word-family pages | 48 | 1.630 | 0.288 | 5.66× |
| Full-data writer, headwords alone | 48 | 1.737 | 0.271 | 6.41× |

The full-data writer trained on 13,019 senses from the original 7,754 requests. On the independently selected headwords it reconstructed a usable page on 43/48 and abstained on five. Across both 48-case cohorts, the native count outputs are sealed for comparison with the separately trained neural writer and local Qwen3-VL 8B. Their registered masked judgments are pending. The speedups above compare two implementations of the same count writer on one CPU. A matched-quality cost ratio against the 8B model remains unmeasured. [Full model and headword CLI](../models/full_definition_count/README.md) · [Independent 96-case verification](evidence/count_writer_matched_assessment/native_check.json) · [Prospective three-writer comparison](count_writer_matched_assessment_protocol.md)
