# A bank of observed openings makes 5,806 more training revisions expressible

On the second 32,768 WikiSplit training pages, the original source-copy grammar could reproduce **338** exact two-clause revisions (1.03%). Allowing an opening from a frozen 256-entry bank raised this to **6,144** (18.75%). The gain of 5,806 pages was identical when the retained suffix had to cover at least three words and half the second clause. These counts measure the availability of exact supervision when the target is known. A writer would still have to select the opening and its location from the source alone. [Registration, committed before counting](clause_opening_availability_protocol.md) · [Result receipt](evidence/clause_opening_availability/result.json)

The bank was built on the preceding 32,768 training pages. Of 12,675 pages with an exact first clause and a sufficient legal suffix, 9,635 had at most four opening words. They supplied 3,443 distinct openings. “It” (934), “The” (760) and “He” (547) were the most frequent. The 255 selected nonempty openings covered 6,256 observations. The reserved empty opening had zero qualifying observations in this half. On the comparison half, 76 revisions were expressible by both bank and copy, 262 by copy alone, and 5,806 by the bank alone. [Frozen openings, frequencies and first occurrences](evidence/clause_opening_availability/bank.json)

| Exact support on the comparison half | Pages out of 32,768 |
|---|---:|
| First target equals a source prefix plus the period | 15,652 |
| Second target has a sufficient source suffix, considered on its own | 26,568 |
| Exact first target and sufficient suffix starting at or after its cut | 12,803 |
| Same, allowing up to four arbitrary opening words | 9,812 |
| Same, allowing a bank opening or an earlier source span | 6,144 |

With only one retained word required, all 15,652 exact first targets admit some arbitrary second opening. That upper bound falls to 9,816 when the arbitrary opening is capped at four words. The stronger suffix requirement makes the bound more informative by requiring a substantial part of the second clause to come from the source.

**Case matters chiefly in the second clause.** With the two sides assessed separately, 15,314 pages have an exact first side alone, 379 have a source-copyable second side alone, and 338 have both. All 338 admit a common cut. Relaxing word equality to allow Unicode case-fold matches on the first side alone raises exact-copy support from 338 to 341. Relaxing it on the second side alone gives 5,258, and relaxing it on both gives 5,324. Of the bank's 5,806 additional pages, 4,032 also pass the second-side case-fold diagnostic and 1,774 still require more than that relaxation. [Per-page flags](evidence/clause_opening_availability/pages.jsonl.gz)

A second pass rerendered tokens from the pinned original training rows, enumerated legal suffixes and earlier spans, and reproduced the bank and every comparison row. Both passes together used one CPU core for 29.8 seconds and peaked at 938 MiB RSS. The corpus and its derived opening annotations credit Wikipedia contributors via WikiSplit under CC BY-SA 4.0. [Audit code](../scripts/audit_clause_opening_availability.py) · [WikiSplit attribution](https://github.com/google-research-datasets/wiki-split) · [License](https://creativecommons.org/licenses/by-sa/4.0/)
