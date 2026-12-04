# German proposition recovery from pictured Egyptian

On each representative panel, both readers credited one of 24 learned answers with the complete German proposition. The learned writer returned exactly the intact nearest training translation in all 128 cases. Consequently it had zero whole-meaning gains and zero losses against retrieval, and neither the development criterion nor its test replication passed. Against exchanged sources the learned writer gained one whole answer and lost none on each panel, a difference of +4.17 percentage points (paired 95% interval 0 to +12.50). The paired difference against retrieval was zero in every bootstrap draw. [Assessment and agreements](evidence/tla_translation_assessment/result.json) · [Independent recount](evidence/tla_translation_assessment/recount.json)

| Cohort | Method | Whole, readers A / B | At least partial, readers A / B | Sources |
|---|---|---:|---:|---:|
| DEV | Learned / intact nearest / shuffled, each | 1 / 1 | 13 / 10 | 24 |
| DEV | Exchanged source | 0 / 0 | 0 / 0 | 24 |
| DEV | Pictured Qwen3-VL 8B | 0 / 0 | 1 / 0 | 24 |
| TEST | Learned / intact nearest / shuffled, each | 1 / 1 | 10 / 9 | 24 |
| TEST | Exchanged source | 0 / 0 | 0 / 0 | 24 |
| TEST | Pictured Qwen3-VL 8B | 0 / 0 | 0 / 0 | 24 |

The readers agreed on whole versus less than whole for 72/72 distinct replies in each cohort. On the full fidelity scale they agreed on 68/72 in DEV (κ = 0.804) and 71/72 in TEST (κ = 0.940). Reader A previously reviewed other project language panels and contributed to the bilingual-substitution theory. Reader B reported no prior case-specific knowledge and noted that the accompanying Unicode readings clarified transliteration signs missing in the review font. Neither claims native-speaker or Egyptological certification. Both readers' individual, case-specific judgments are preserved. [Reader A](evidence/tla_translation_assessment/reviewer_primary.json) · [Reader B](evidence/tla_translation_assessment/reviewer_secondary.json) · [Rejoined arm instances](evidence/tla_translation_assessment/judgments.jsonl.gz)

## First whole answers and misses

There was no learned-only gain or nearest-only gain in either representative sample. Both complete answers came from intact training translations. In DEV, the first complete answer, Late Egyptian row 887, was *„(Nur) um Wache zu stehen, macht er Rast.“* Both readers accepted the purpose of standing guard and stopping to rest. In TEST, Late Egyptian row 1498 returned the short transition *„Eine andere Sache:“* for the edition's *„Eine weitere Sache. Folgendes:“*. These were also the first learned-only successes against exchanged context. The credited DEV source had a reference four-word run in FIT. The credited TEST reference had no such match.

In the first DEV miss, Late Egyptian row 408, the source reference said *„Ich bin das Schiff,“* and the retrieved answer said *„Die andere in ihrem Besitz gehörte mir.“* The first TEST miss, Late Egyptian row 1097, returned a name, *„Abed.“*, for an edition statement about months arising in reverse order. Selection uses original source order within each preselected panel. The specimen archive contains the hieroglyph strip, actual outputs, and German reference renderings alongside the original row addresses. [Specimen index](evidence/tla_translation_assessment/specimens.json) · [Original PNGs](evidence/tla_translation_assessment/specimens.zip)

## Why the edit made no difference

The learned and shuffled editors returned the intact nearest German translation on every source. The source-side change exceeded the permitted edit class on 55 DEV and 53 TEST lines. On the remaining 9 and 11, the fit supplied no eligible independent bilingual witness. Every native response ended at the end of a training template. All four arms scored 0/64 exact in each cohort, and no arm produced a new German surface. Every held target differed from all complete training translations. With zero changed outputs, the registered changed-case test has no denominator. The study cannot estimate the chance that an applied edit repairs or damages a translation. [Exact ledger and coverage](evidence/tla_translation_assessment/exact.json) · [Training and edit rule](tla_analogical_writer_protocol.md)

| Source/reference measure | DEV | TEST |
|---|---:|---:|
| Source components | 64 | 64 |
| Attached edition translations, including duplicate addresses | 64 | 65 |
| Distinct target surfaces, summed per source | 64 | 64 |
| A reference shared a four-word run with FIT | 7 | 12 |
| Four words available, no matching run | 53 | 46 |
| All references shorter than four words | 4 | 6 |

The four-word comparison preserves punctuation and case. It measures recurring wording and can include conventional editorial phrases. Complete-source and complete-reference duplication are excluded by the split. The editions supply no stable ancient document ID. Blocks of eight adjacent release rows and transitively shared whole source or target images define the components. Hence related documents and formulae can cross splits. Earlier project analyses examined source structure across all 16,379 rows and structural labels on a subset. This subset included 13/64 DEV and 12/64 TEST lines, including 3/24 and 4/24 in the representative samples. The historical corpus is mostly Late Egyptian in these panels, 20/24 and 23/24. [Source qualification and exposure](tla_translation_data_result.md) · [Original split and pre-fit amendment](tla_translation_data_amendment.md)

## Wording overlap

The following chrF2 scores are mean fractions on a 0–1 scale. Each source contributes its best score over all authentic alternatives. Spaces are removed before forming contiguous n-grams of length one to six. The calculation averages clipped precision and recall over the orders supported by both strings and combines them with β = 2. Native scores compare 32-pixel tile identities. The smaller panel uses Unicode for all arms, including Qwen's original UTF-8 response. No wording score enters the semantic grade.

| Cohort and unit | Sources | Learned, nearest and shuffled | Exchanged | Qwen3-VL |
|---|---:|---:|---:|---:|
| DEV, native glyphs | 64 | 0.2279 | 0.1186 | — |
| TEST, native glyphs | 64 | 0.2475 | 0.1116 | — |
| DEV, Unicode | 24 | 0.2745 | 0.1167 | 0.1522 |
| TEST, Unicode | 24 | 0.2130 | 0.1030 | 0.1535 |

The three identical columns of native output reduce to one value per row. The word-edit ledger is empty because no edit was applied. [Wording receipt](evidence/tla_translation_assessment/wording.json) · [Per-source native scores](evidence/tla_translation_assessment/native_chrf2.jsonl.gz) · [Per-source Unicode scores](evidence/tla_translation_assessment/panel_chrf2.jsonl.gz)

## Materials and assessment limits

The 12,712 training rows contain 9,762 distinct pictured sources and 9,220 distinct German targets in 87 components. Each 64-source cohort has one held source per component. A source-only hash selected 24 distinct components in each before fitting. Both full native releases and the 48 Qwen outputs or failures were frozen before either held reference join. The Qwen archive contains 45 natural stops, two token caps and one failed, empty response. All 48 remain in its denominator. The failed request was the final addressed call when the host reached its memory limit. Qwen generated UTF-8 that was rendered for review; the student emitted native glyph tiles. Public-corpus exposure in Qwen pretraining is unknown. [Pre-fit assessment](tla_translation_assessment_protocol.md) · [Native release](evidence/tla_translation/freeze.json) · [Comparator and interruption](tla_qwen_translation_result.md)

Both model reviewers received the same 144 distinct source–answer pairs in independent opaque orders. They saw the original hieroglyph PNG and the candidate and all authentic German translations set in the same font and layout. The join restored all 240 arm instances per reviewer. A complete answer required intelligible German, all recoverable propositions and a complete termination. Exact spelling was unnecessary. The source images encode a linear typesetting of the published hieroglyphs. These reference-assisted judgments provide no human or independent Egyptological validation.

The hieroglyph strings and authentic German translations come from the Thesaurus Linguae Aegyptiae editions *Original Earlier Egyptian sentences*, v18 premium v1.1 (2024), and *Late Egyptian sentences*, v19 premium v1.0 (2025), licensed CC BY-SA 4.0. Editors are Tonio Sebastian Richter and Daniel A. Werning for the Berlin-Brandenburg Academy of Sciences and Humanities, and Hans-Werner Fischer-Elfert and Peter Dils for the Saxon Academy of Sciences and Humanities in Leipzig. Source row IDs and the German references used in each comparison remain in the two ledgers. [DEV](evidence/tla_translation_assessment/dev.exact.jsonl.gz) · [TEST](evidence/tla_translation_assessment/test.exact.jsonl.gz) · [Corpus provenance](../datasets/ilm_etym/sources.json)
