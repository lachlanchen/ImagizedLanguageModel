# Which sentence changes survive when an unfamiliar word has a different length?

A writer fitted to 32,768 English Wikipedia examples learned to rearrange whole spans of pictured words. On the next 256 source families, it reproduced both two-clause targets on both source versions for 42 families. The matched writer that accepted only span lengths seen in training succeeded on 20. Allowing lengths to change gained 26 complete families and lost four. All 1,536 replies were reproduced from pictured input by the saved model. The groups and pixels agreed with the direct inference path in every case. None of the 256 families had an original or edited page identical to a fitted source. These are held examples for this CPU experiment within the separately scheduled neural writer's training release. [Preregistered comparison](visual_span_grammar_protocol.md) · [Fit, individual decisions and runtime](evidence/visual_span_grammar/result.json) · [Complete raw image archive](evidence/visual_span_grammar/outputs.zip)

| On both source versions | Literal reading | Fixed lengths | Flexible lengths |
|---|---:|---:|---:|
| Exact pair of two-clause replies, out of 256 | 0 | 20 | 42 |
| Witnesses retained in their required clauses, out of 256 | 0 | 108 | 183 |
| Learned rule applied in both replies, out of 256 | 0 | 120 | 238 |
| Individual replies falling back to quotation, out of 512 | 512 | 268 | 35 |

The 1,709 learned rules can copy a span, move it and write it again. Their source anchors and newly written words comprise 226 distinct pictured literals. The fitting pairs contained 934,109 output word positions. Counting and inducing the rules took 1.61 seconds on one CPU core. Source checks, fitting, packaging and held inference took 14.25 seconds and peaked at 726 MiB resident memory. These times exclude corpus preparation and manual assessment. Synchronous phrase rules have a long history in statistical translation. The present comparison tests whether changing the permitted length transfers a learned edit to a stream of native glyph images. [Model and runnable examples](../models/visual_span_grammar/) · [Chiang, 2005](https://aclanthology.org/P05-1033/)

## Exact targets and English quality

DiscoFuse created its split sentences with rules. In the first exact family, the photographed words in the model's second output read “He was became an articled clerk.” The reference contains the same error. On the first miss, a reply about nineteenth-century typewriters omits the subject of its second clause. [First exact reply](../models/visual_span_grammar/examples/exact/0-answer.png) · [First miss](../models/visual_span_grammar/examples/miss/0-answer.png) · [Geva et al., 2019](https://aclanthology.org/N19-1348/)

One implementation collaborator assessed 68 distinct, bitmap-verified original replies. The review included all 42 both-exact families and 32 consecutive families selected without regard to success, with six in both groups. The first release-order success and miss had already been inspected. An answer needed two independently grammatical sentences and preservation of the original events, participants and material relations to pass both criteria. For example, splitting a causal statement into two standalone facts can preserve each fact while dropping the reason given on the page. Concessive, causal and scope judgments remain open to independent human review. The sample contains adjacent passages on related topics. [Review protocol](visual_span_english_reading_protocol.md) · [Frozen case-specific readings](evidence/visual_span_grammar/english_review/verdicts.json) · [Joined scores](evidence/visual_span_grammar/english_review/result.json)

| Original-page cohort | Two grammatical sentences | Meaning preserved | Both |
|---|---:|---:|---:|
| Exact on both versions, 42 families | 25 | 26 | 14 |
| Consecutive slice, 32 families | 9 | 20 | 7 |

## Historical ink and natural explanations

The 250 exchange families also received two modern Chinese glyphs and two genuine EVOBC oracle-bone specimens for 言 and 中, substituted at the same positions as the English witnesses. The flexible writer reached 41 complete families and 177 two-direction bindings with each presentation. On 231 of the 232 families where it used a learned rule on both English versions, writing from the historical input gave exactly the result of substituting the two specimens into its English replies. These findings establish visual transport of unfamiliar source shapes in an English sentence plan. Recognition of the ancient shapes' meanings is a separate task. The Lean model proves within-rule transport under compatible injective relabelling and exhibits a source with ambiguous span boundaries. [Historical specimen results, provenance and originals](evidence/visual_span_specimen/README.md) · [Formal statement and limits](visual_span_grammar_proof.md)

On 24 fresh Wiktionary naming-reason entries, neither fitted writer applied a rule to the retrieved passage. Each gave the reader's quotation on all 24 pages. Two assessors independently reviewed 24 unique masked outputs, covering all 72 source–system combinations. Both credited 22 central reasons and zero complete two-sentence replies; both credited a self-contained answer of any length on only two entries. The two verdict sets differed on standalone status for three entries. The natural-transfer criterion failed. This identifies two separate opportunities: learning transformations from naturally authored dictionary explanations, and evaluating source faithfulness and grammar independently of a generated target. [Natural transfer protocol](visual_span_dictionary_protocol.md) · [Frozen reviews and results](evidence/span_dictionary_transfer/result.json)
