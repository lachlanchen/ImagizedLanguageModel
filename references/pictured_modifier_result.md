# A pictured request can name the right specimen and still select the other one

On the earlier Chinese questions asking for a list without a gloss, the ordered reader raised exact answers from 2/64 to 64/64. On different questions, switching the two stage names often produced precisely the same image. The historical writer, page and calibrated cue bank were fixed throughout. The deployed system retains its original fragment reader. [Registered comparison](pictured_modifier_protocol.md) · [Run the three readers](../models/pictured_modifiers/)

## Where the ink enters the decision

The three classifiers learned from 4,646 rendered instructions, with the same normalized hashed fragment counts, equal class weights and regularization. Each has 393,228 stored coefficients including intercepts. The local model counts fragments of one through four image cells. The pooled and ordered models also use the 12 cells on either side of matched pictured names for three stages, a meaning note, and early and late temporal endpoints. Only the ordered reader assigns distinct feature channels to the two sides. The supplied alias lexicon and exact cell alignment are part of the method. This comparison does not test unfamiliar typefaces.

One CPU thread fitted the local, pooled and ordered readers in 14.4, 11.5 and 9.7 seconds, respectively, including feature matrix creation and fit inside the timed section. The ordered weights and pictured aliases occupy 652,980 compressed bytes. The shared 226,612-parameter writer, the bank of 326 printed instructions, upstream data generation and independent authoring cost additional time and storage. [Fit and hashes](evidence/pictured_modifiers_v1/fit.json) · [Implementation](../ilm/visual_lm/modifier_reader.py)

## Measured transfer

Each language contributes four stage-selection frames used with three stage pairs, four include/omit pairs and four chronological-order pairs. Two Chinese stage-selection frames come from a previously published independent lexical panel. The system receives one pictured request at a time. Both members must select their intended operation for a paired routing credit.

| Both requests correct | Original fragments | Expanded local | Pooled context | Ordered context |
|---|---:|---:|---:|---:|
| English, 20 pairs | 3 | 4 | 6 | 8 |
| Chinese, 20 pairs | 5 | 6 | 4 | 6 |

The ordered reader achieved 3/12 reciprocal stage selections in each language. On Chinese gloss questions it strictly preferred the right member of the two relevant operations in both directions on 4/4 pairs. On two of those a third operation obtained a higher score. For the two intended classes let their score difference be u on the first query and v on the reversed query. Strict reciprocal preference holds exactly when the absolute mean of u and v is less than half of u minus v. The formal proof also accounts for the other competitors. [Lean](../formal/span_list/ModifierPreference.lean) · [All multiclass decision scores](evidence/pictured_modifiers_v1/routes.json)

We reserved eight partial entries. Only three fresh complete families remained after excluding training, development and the two preceding panels. We included all three and evaluated the original and five source edits. The table counts pairs for which the reference images were actually different. Exact credit requires both correct images and both autonomous stops.

| Both answers exact on changed requests | Original fragments | Expanded local | Pooled context | Ordered context |
|---|---:|---:|---:|---:|
| English stage, 280 | 19 | 52 | 77 | 77 |
| English gloss, 104 | 0 | 26 | 52 | 52 |
| English order, 72 | 36 | 18 | 18 | 54 |
| Chinese stage, 280 | 95 | 121 | 70 | 70 |
| Chinese gloss, 104 | 16 | 26 | 8 | 53 |
| Chinese order, 72 | 18 | 0 | 18 | 18 |

On the previous confirmation pages the ordered reader retained 32/32 complete six-version trials per language, 326/326 present-stage and 154/154 absent-stage answers. The earlier Chinese reverse questions improved from 26/64 to 32/64. However, the owner's combined question about 言 elicited only the oracle stage from the ordered reader. The deployed fragment system gives the earlier verified full answer. These observations and the new-panel scores miss the registered adoption criteria. [All counts, including coincident reference images](evidence/pictured_modifiers_v1/result.json)

The independent recount checked 14,976 stopped-answer comparisons using 1,126 archived PNGs over 138 pages and reproduced the earlier fragment scores. The paper shows a raw failure on 寮. The four public examples include first successes and first failures in both languages. [Recount](evidence/pictured_modifiers_v1/audit.json) · [Real replies](../models/pictured_modifiers/examples/) · [Wording qualification](evidence/pictured_modifiers_v1/wording_review.md)

The first local author produced unusable bare stage names, repeated questions, and single endpoints where an ordered list was needed. This draft is preserved unscored. The replacement author often paraphrased the whole question. The results therefore cover both instruction direction and other differences in wording. Twenty pairs do not represent twenty independent syntactic constructions per language. Prior to scoring, a training template substitution that affected capitalized English words was fixed and both completed and partial unscored drafts were archived locally. The three weights reported above were all fitted on the corrected bank. [Procedural record](pictured_modifier_panel_correction.md)
