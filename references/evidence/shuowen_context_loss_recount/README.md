# Original opening losses from the photographic and quotation inputs

Giving the ordered reader the genuine quote saved **0.313 bits per family on DEV** against exchanging quotes, with a paired 95% interval of 0.038 to 0.638. The TEST estimate was **−0.056** with an interval of −0.257 to 0.170. The image-only reader assigned more probability to the recorded wording on average in both splits. The comparison uses all 40 DEV and 41 TEST families. [Independent recount](result.json) · [Producer comparison](comparison.json)

| Original opening measure | DEV | TEST |
|---|---:|---:|
| Body glyph positions | 77 | 74 |
| Glyph absent everywhere in the FIT target bodies | 12 | 12 |
| Glyph seen in FIT only at another position | 8 | 4 |
| Total positions costing 8,202 bits in every mode | 20 | 16 |
| Families containing at least one such position | 17 | 14 |
| Shared fallback cost, bits | 164,040 | 131,232 |
| Ordered loss including fallback, bits per family | 4,115.829 | 3,216.712 |
| Ordered loss after subtracting that shared cost, total bits | 593.141 | 653.187 |

The inherited 5,626 FIT openings supply the body-length and per-position glyph counts. The 345 FIT quotation strips supply counts of visible glyphs, their offsets from the mask and the opening glyph at each destination. The recount summed the normalized counts directly for each target glyph and used the archived optical posterior. It read each original answer PNG. Complete pixel matches on DEV/TEST were 1/0 for ordered, 1/0 for bag, 0/1 for image, 0/1 for exchanged and 1/0 for quotation alone. The maximum disagreement with the producer was 7.11 × 10⁻¹⁵ bits for an opening, with all eight paired intervals agreeing to within 10⁻¹⁵ bits at both ends. The audit took 2.10 seconds on one CPU with zero swap. [Cell ledger](rows.jsonl.gz) · [Independent reference-pixel verification](../shuowen_usage_data/reference_replay.json) · [Recount code](../../../scripts/recount_shuowen_context_loss.py)
