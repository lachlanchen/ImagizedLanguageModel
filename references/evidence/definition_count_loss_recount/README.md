# Recount of definition likelihood on the internal family split

The ordered model assigned higher probability to the observed definitions than the bag model and the exchanged-gloss model on both splits. Its paired intervals against the plain model include zero on both splits. The registered requirement for an advantage over all three controls therefore fails. [Registration](../../definition_count_writer_protocol.md) · [Full-precision recount](result.json)

Differences are control loss minus ordered loss in bits per character cell. Positive values favor ordered. Each interval is a 95% bootstrap interval over families. The sensitivity columns exclude each sense whose complete wording occurs as a TRAIN base gloss, retaining the other senses of that source.

| Split | Control | All senses, mean [95% interval] | Excluding TRAIN clue matches, mean [95% interval] |
|---|---|---:|---:|
| DEV | Bag | 0.00928 [0.00085, 0.01784] | 0.00928 [0.00088, 0.01779] |
| DEV | Exchanged | 0.10791 [0.07957, 0.13843] | 0.10857 [0.07959, 0.13912] |
| DEV | Plain | 0.01625 [−0.01290, 0.04683] | 0.01810 [−0.01086, 0.04884] |
| TEST | Bag | 0.01693 [0.00922, 0.02490] | 0.01685 [0.00905, 0.02498] |
| TEST | Exchanged | 0.08913 [0.06284, 0.11765] | 0.08828 [0.06224, 0.11628] |
| TEST | Plain | 0.00186 [−0.02560, 0.03150] | 0.00279 [−0.02456, 0.03226] |

The recount authenticated 699 DEV rows in 422 families and 641 TEST rows in 397 families. The original PNGs gave 60,654 DEV and 50,113 TEST character cells including one stop per sense, with 11,108 and 9,325 word decisions respectively. All 2,201 source–sense attachments, native image addresses and exchanged donor IDs matched. Removing TRAIN clue matches excluded 30 of 1,183 DEV senses (29 distinct wordings) and 23 of 1,018 TEST senses. This left 688 rows in 416 DEV families and 632 rows in 394 TEST families.

The calculation uses the released per-sense bit costs. A separate SQL aggregation pooled senses within rows and averaged rows within families. Both sets of 10,000 bootstrap samples used the registered family order and seeds. The largest difference from a published interval endpoint was 4.2 × 10⁻¹⁷ bits per cell. This measures the likelihood of supplied definitions on two partitions of previously public training material. [Frozen scores](../definition_count_loss/result.json) · [Recount implementation](../../../scripts/audit_definition_count_loss.py)
