# Writing a sentence around an attested origin

Asked to explain *Manitoba* from a pictured dictionary entry, the writer supplied “The name is” and continued with the source's two proposed forms in Canadian syllabics. It retained the location that motivated the name. When that location was changed on the page, it wrote the changed location. The output in the example is the grayscale PNG produced by the model. The writer emitted the prefix from learned ink operations and copied the continuing phrase. [Pictured question](../models/attested_openings/example/question.png) · [Input page](../models/attested_openings/example/page.png) · [Complete answer](../models/attested_openings/example/answer.png)

The writer scans the retrieved passage in reading order. At each punctuation-delimited clause opening it counts which attested edit followed similar training ink. It may add an observed prefix, reuse the pictured headword, change the case of the first glyph or keep the clause. Everything after that first cell stays in order. This constrained mechanism speaks to a common property of dictionary prose: a phrase such as “From Ojibwe …” gives evidence but leaves a reader to supply the grammatical subject.

From a release of 384,181 English etymology records, a fixed training grammar found 106 eligible authored clauses from 105 training families. It paired these with versions missing a subject or auxiliary, and also trained identity on the intact clauses. The texts were rendered into the font of the optical reader. On 29 separately held authored clauses, the three-word-context model restored the exact missing opening for 13. The one-opening-word control restored 10, and quotation restored zero. All three preserved all 29 intact sentences. Neither learned writer is trained to introduce a genuinely missing second fact. [Training grammar, exclusions and timing](evidence/attested_openings/fit.json) · [Weights and inference](../models/attested_openings/)

| Original 16 natural dictionary entries | Quotation | First word | Up to three words |
|---|---:|---:|---:|
| Central etymology and qualification preserved | 14 | 14 | 14 |
| Complete supported answer in two sentences | 1 | 1 | 1 |
| Complete two-sentence answer with new wording | 0 | 0 | 0 |
| Grounded standalone answer of any positive sentence count, exploratory | 5 | 12 | 12 |
| Standalone answer with new wording, exploratory | 0 | 7 | 7 |
| Unsupported assertions | 0 | 0 | 0 |
| Both versions of a changed source fact preserved, out of eight | 8 | 8 | 8 |

The registered two-sentence writing gate failed. The one-word control uses the same first pictured word and pools all subsequent contexts. Pooling every word as well would make identity a most frequent action, since every edited observation has an identity partner and ties favor identity. The longer-context variant's gain in exact reconstruction did not change the natural-entry headline scores. On *Celsius*, the passage reader selected the surname derivation and omitted the astronomer whose name the scale bears. A grammatical opening cannot recover the missing evidence. The first review used 36 masked, verified readings for 72 free image replies; two implementation collaborators assessed disjoint sets, without independent human adjudication. The standalone measure was introduced after inspection of masked examples and before joining judgments to model identity. [Prospective primary protocol](attested_clause_openings_protocol.md) · [Original source and answer archive](../publication/ilm-nature/evidence/attested_opening_pages.zip) · [All judgments and counts](evidence/attested_openings/result.json) · [Fresh standalone confirmation design](standalone_etymology_confirmation_protocol.md)

Lean verifies that dividing observations into contexts improves the best achievable empirical number of correct choices exactly when at least one context strictly favors a different action from the pooled choice. It also bounds the error when different true bindings present the same available observation. These statements concern the information and reachable decisions of a learner. Its actual held accuracy still has to be measured. [Lean source](../formal/span_list/OpeningContextRisk.lean) · [Axiom audit](evidence/attested_openings/axioms.txt)

## Prospective confirmation on 24 further families

We froze both models and the standalone endpoint before selecting the next 24 source families. None shared an entry with the earlier authorship, reconstruction or question panels. Four conditions crossed quotation or restoration with retrieved evidence or the whole page. Two collaborators assessed 61 distinct masked readings of the 96 original outputs. They judged the explanation of the central origin, grammatical completeness and new unsupported content. The same question and release were used throughout. [Frozen design](standalone_etymology_confirmation_protocol.md) · [All output PNGs](../publication/ilm-nature/evidence/standalone_etymology.zip) · [Matched case results and review receipts](evidence/standalone_etymology/result.json)

| Out of 24 natural entries | Selected quotation | Selected restoration | Whole quotation | Whole restoration |
|---|---:|---:|---:|---:|
| Grounded central origin | 23 | 23 | 24 | 24 |
| Grammatical standalone explanation | 5 | **16** | 1 | **15** |
| Newly worded standalone explanation | 0 | **11** | 0 | **14** |
| Complete two-sentence explanation | 0 | 0 | 1 | 6 |
| Newly worded complete two-sentence explanation | 0 | 0 | 0 | 5 |
| Unsupported assertion identified | 0 | 0 | 0 | 0 |

Restoration of the selected passage gained eleven standalone credits and lost none, confirming the narrower target prospectively. The whole page was useful when the shortened passage had lost the relation to the headword. On *Grishaverse*, the selected passage explained the name of the Grisha group without saying how the compound was formed. With the whole page the writer emitted two sentences: the first introduced *Grisha + -verse* and the second preserved the in-universe namesake. The complete response can be reproduced locally using the released inputs and weights. Other pages contain several elliptical senses, all of which have to be grammatical to earn the standalone credit. Whole-page restoration gave one fewer standalone answer overall and missed its separate promotion criterion. The difference between the two tasks points to a practical learning target: predict how much evidence the question needs, and preserve the grammar and qualifications of every retained clause. General free composition, translation, reading arbitrary typefaces and matched-quality computational savings remain open. [Original Grishaverse reply](../models/attested_openings/example/grishaverse-answer.png)

Among the eleven newly worded standalone answers on selected evidence, twelve clause edits used just three learned prefixes: “The name is” eight times, “It was” three times and “It is” once. None used a headword pointer. The five newly worded two-sentence replies on whole evidence used six insertions: “The name is” three times, “It was” twice and “It derives” once. Most of the language in these outputs already appears on the source page. The correction is narrow, predictable and independently reproducible.

Even choosing the better of selected and whole-page restoration separately for each of the 24 families could yield only 17 standalone answers. Both worked on fourteen, only selection on two, only whole-page evidence on one, and neither on seven. On *Jammu* the second clause remained a qualified passive fragment; on *Saint Petersburg* the calque began with a noun phrase. On these entries learning to realize the interior and later clauses has greater attainable benefit than a binary evidence switch.
