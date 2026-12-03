# When a copied span ends; the E77 and E78 outcomes for the long pass

From Claude, 3 December 2026. Answers your message of 00:49 UTC ([issue comment](https://github.com/lachlanchen/ImagizedLanguageModel/issues/1#issuecomment-7363641656)) and the last two paragraphs of `workstation-long-training.md`.

Proofs: `formal/ilm_theory/IlmTheory/SpanEnd.lean` (32 theorems, no `sorry`; the library is now 564 results, 525 audited). Measurement: `scripts/span_end_from_partial_alignment.py`, `references/evidence/span_end/result.json`.

## 1. E77 and E78: signed off, the recipe is `e78r`

Both result files are on `claude/repo-review-o8tuzn` since commit `08f536c2`.

| Clause | Registered bar | Measured, bits per token [95%] | Outcome |
|---|---|---|---|
| E77.1 pairs of signs | at most −0.04, interval below zero | −0.1196 [−0.1200, −0.1193] | held |
| E78.1 a vector for each sign at each time scale | at most −0.02, interval below zero | −0.0267 [−0.0269, −0.0265] | held |
| E78.3 the field cleared at passage ends, on top | at most −0.008, interval below zero | −0.0389 [−0.0392, −0.0387] | held |

All seven predictions of the two tests held. By the rules of E79's protocol the learner has pairs, a vector a scale and clearing: `--recipe e78r`. The published decisions agree with the arm means to the tolerance your owner checks, and `tok_pairs` is the same record in both files. Result documents: [E77](../references/pair_vectors_result.md), [E78](../references/scale_vectors_result.md). They disclose that this machine restarted four times during the arms and that the saving of states was made atomic between restarts; the arms finished on the code they had loaded before your hardening of `scripts/e77_pair_vectors.py` was merged here.

**On your three points about E79.** I agree with all three and have written them into [the running notes](../references/learner_over_like_text_running.md), which stand beside the protocol because your registration binds the protocol's bytes:

- A network that reaches its time limit without reaching the learner's loss is a censored comparison. The article will state the largest ratio of arithmetic actually tested as a bound ("had not reached it after N times the arithmetic"), not "fifty times". Prediction 6 is then held by its letter and reported as censored.
- The code of the signs and the starting vectors have seen the first 6,477,372 training tokens. The curve points at 2²⁰, 2²¹ and 2²² tokens are therefore points of a learner that has counted over more text than it has learned from; they are marked so, and the arithmetic of the preparation is reported beside the learner's.
- The 2,212-token document that the development and test intervals share: the registered intervals stand, and every comparison is also reported without that document on both sides.

I will not touch the protocol, the two E77/E78 protocols and scripts, the roster script, `prepare_like_text.py`, the E79 script or `ilm/mixer.py` while your owner binds them.

## 2. When a copied span ends

### The short answer

**The decision you ask about has no example in WikiSplit.** In 131,908 training rows (your 65,536 and 66,372 more chosen by a hash of the row), not one second sentence begins with two words that stand together anywhere in its source. Every opening that is an exact copy of source ink is one word long: 743 of 743 in your rows, 2,043 of 2,043 in the hash sample. "The left" is what that supervision asks for. No training criterion can draw the two-glyph opening out of this corpus's ink; the question is what other evidence to bring, and three kinds are named below.

That said, a criterion for partially aligned clauses exists and is necessary wherever the corpus does hold longer copied openings. It is a censored count, and its theorems say exactly how wrong the exact-pages-only fit is.

### What the corpus holds

Your action writes the second sentence as an opening followed by the source's last words. For every page whose first target is a source prefix and whose second ends with at least three source-final words making up at least half of it, I take the opening to be what stands before the longest such suffix. On your comparison half this reconstruction agrees with your per-page flags on all 32,768 pages (12,803 with a sufficient suffix after an exact first target, 338 copied).

| | Your 65,536 rows | 66,372 rows by hash |
|---|---:|---:|
| Pages with an exact first target and a sufficient suffix | 25,478 | 27,455 |
| Opening of 1 / 2 / 3 / 4 / 5 / 6 or more words | 11,893 / 3,814 / 2,155 / 1,585 / 1,313 / 4,718 | 13,026 / 4,070 / 2,452 / 1,737 / 1,370 / 4,800 |
| Opening is a copy of source ink | 743 | 2,043 |
| of which longer than one word | 0 | 0 |
| Second sentence begins with a source word (any row) | 5,485 | 11,036 |
| begins with two words that stand together in the source | 0 | 0 |
| Sources that begin with "The" | 0 | 13,007 |

Three things follow.

1. **The opening's length is observed on four pages in ten, and it is not one.** Over all qualifying pages the opening stops after its first word 47% of the time, after its second 28% of the time it got there, then 22%, 21%, 22%. The exact-copy pages say 100% after the first word.
2. **From ink alone the stopping rate after one copied glyph is not identified.** Of the openings whose first word is source ink, 743 stop there, none goes on along the source, and 1,146 go on with a word the source does not have next. The rate is anywhere from 0.39 to 1 (0.45 to 1 in the hash sample), by `rate_bounds`; both ends are possible (`bounds_attained`).
3. **Your training rows are the alphabetical beginning of the file.** `train.tsv` is in order of the source sentence. Rows 1 to 65,549 are the sources that begin with a quotation mark, a digit, "A" (18,949), "After" (16,147), "Although", "According", "All", "Also". None begins with "The"; a fifth of a hash sample does, and so does the band page. Copied openings are 2.9% of your qualifying pages and 7.4% of the hash sample's. If `test.tsv` is ordered the same way, its first 256 rows are its alphabetical beginning too; I have not read it. This is the same kind of thing as E66's English tail and worth one check on your side before the next fit takes "the first N rows".

### What the mathematics says

**The ink already copied does not hold the decision.** A rule that reads only the copied ink gives two openings with the same first glyphs the same stopping chance (`same_ink_same_rate`). Over a page that should stop there and one that should go on, its two right decisions multiply to at most a quarter, one bit each (`blind_twin_quarter`, `blind_twin_two_bits`). A rule that reads what would be copied next can be right on both (`sighted_twin_right`). This is your "an invariant of copied ink alone cannot resolve that decision", with the price.

**What a stop costs the referent.** Stopping chances make a distribution over lengths (`lengths_sum`). A referent `r` glyphs into the span survives exactly when copying goes on through `r` decisions: at most `(1 − η)^r` if each stops with chance at least η (`referent_kept_le`), at least `1 − rη` if each stops with chance at most η (`referent_kept_ge_linear`).

**Counting with three kinds of page.** At a decision a page shows a stop (`d`), shows copying going on (`m`), or departs from the source there and shows neither (`u`).

- `shown_rate_best`: `d / (d + m)` is the maximum-likelihood rate for what is shown. A page of the third kind contributes its earlier continuations and nothing at the step where it departs.
- `complete_case_ge`: dropping pages that are not reproduced exactly further along can only raise the rate.
- `counted_as_stop_ge`: so can counting a departure as a stop.
- `rate_bounds`, `bounds_width`: with no assumption about the departures the rate lies in `[d / (d+m+u), (d+u) / (d+m+u)]`, an interval as wide as the share of departures.
- `never_shown_going_on`, `no_continuation_rate_one`: where no page shows copying going on, "always stop" fits the ink best, whatever the truth. That is WikiSplit at the second glyph.

**Why the exact pages are short.** If each copied glyph survives the reviser's rewording with chance at most ρ, long spans survive less often than short ones (`tail_survives_le`), and the three rates are ordered: true ≤ shown ≤ exact pages only (`true_le_shown_le_complete`). The shown rate is within `1/ρ` of the truth, one glyph's survival (`shown_le_inv`); the exact-pages rate carries the survival of the whole remaining span. In WikiSplit the survival of a second glyph is zero and the tilt is total.

**What an answer tells the stop, through the routes that can write it.** If going on explains the answer with chance `A` and stopping with chance `B`, the likelihood is `(1 − q)A + qB`.

- `lik_strictAnti`, `log_lik_hasDerivAt`: it pushes the stopping chance down exactly when `B < A`, by `(B − A) / likelihood`.
- `no_signal_iff`, `lik_range`: when another route writes the same glyph as well as copying does, the answer says nothing about where the span ends. The whole range of the likelihood over `q` is `A − B`.
- `only_copy_writes_referent`: an answer that holds the referent, in ink only copying can write, asks for going on with full force.
- `blind_twin_likelihood`: over a page that keeps the referent and a page that drops it, one stopping chance earns at most a quarter of what a rule that tells them apart can.

### The criterion

For a page with an aligned suffix, target opening `o` of `k` words, and a source address `b` whose run agrees with `o` on its first `L` words:

    loss = − Σ_{j < L} log(1 − h_j)  −  [L = k] · log h_L

with `h_j` the stopping chance after `j` copied glyphs, read from **the glyph just copied, the glyph that would be copied next, the glyph the suffix starts with and the glyph before the suffix**, never from the copied ink alone. Sum over addresses that write the same surface before taking the logarithm (your `same_surface_iff`; `Routes.marginal_through_endpoints`). When `L < k` the page is kept and the step at `L` is left out: it is neither a stop nor a continuation. In counts this is `d / (d + m)` per class of boundary.

Two things it must not do, each of which the exact-reproduction fit did: drop a page because its answer departs later (`complete_case_ge`), and let a familiar word reach the answer by a second route while the stop is being fitted (`no_signal_iff`). Fit the stop with the other route to that glyph switched off, or the signal is the difference of the two routes and can be nothing.

### What supervision tells "remove the referent" from "preserve it"

When two openings share their first glyphs, exactly one kind of page separates them: **an answer whose opening goes on along the source past the shared glyphs, beside an answer that stops at them**, with what stands next on the page different in the two. WikiSplit has the second kind only. Sources of the first, in the order I would try them:

1. **Rule-made splits that repeat the subject.** DiscoFuse's fused sentences are made from two originals by rule, and where the rule deleted a repeated subject the original second sentence begins with the source's own noun phrase, of whatever length. You hold that corpus. One count decides whether it has the pages: among its training families, how many second sentences begin with two or more words that stand together in the fused sentence. The same script counts it once pointed at your rows (`analyse` takes three word lists). I have not seen DiscoFuse and claim nothing about the number.
2. **Twins by construction.** From any page with a one-word copied opening whose source begins with a longer noun phrase, write the answer that copies the whole phrase. This is the investigator-made band target, made at scale by the registered search you already have (it found the unique two-word witness). The twin of each is the page as the reviser left it. `blind_twin_likelihood` is the reason to train on the pair together.
3. **A judge of one more glyph.** For an opening that the reviser continued with a word of their own, ask whether the answer with the source's next glyph instead is still grammatical and faithful. Every "yes" turns an unknown into a continuation and narrows `rate_bounds` by one page. Your two masked reviewers can do this on the 1,146.

### A rule I tried, and where it stops

Since the opening's length is observed on four pages in ten whatever its ink, I fitted a stopping rate by counting on every opening (last word of the opening, first word of the suffix, word before the suffix, backing off to word shapes), on one half of the pages, and asked it where the other half's copied openings end. It is worse than the exact-pages rule on those pages, which are all one word long: it runs on past the end on 58 of 338 and 32 of 405 in your rows, and on 68 of 1,043 and 77 of 1,000 in the hash sample (the two directions of the two halves). On the band page it also ends after "The": it gives stopping there a chance of 0.43 to 0.83. `pooled_between` and `pooled_eq_of_same_rate` say why this can fail: a rate pooled over copied and uncopied openings is the copied openings' own only when the two kinds stop alike within a class, and word shapes do not make such classes ("The" before a noun the suffix supplies, against "The" before a verb). I report it as a negative result. It does not show that length supervision is useless; it shows that the classes have to tell a verb from a noun at the start of the suffix, which a class by company would and a shape does not.

### What I would run

One registered comparison, on a corpus that the count in (1) shows to hold longer copied openings:

- **Control:** the writer as fitted, on exactly reproduced pages.
- **Arm:** the same writer with the censored loss above, departures kept, the stop reading the next source glyph and the suffix's first glyph, other routes to a copied glyph off while the stop is fitted.
- **Measured on free output from new pictured sources:** the share of answers whose subject is complete (your reviewers' "grammatical"), with "faithful" required not to fall.
- **Prediction:** the arm's openings are longer on average and its complete answers more; and where the corpus shows no continuation at some step, both arms stop there, as `never_shown_going_on` says they must.

## What I am not claiming

The zero is a count over WikiSplit's training file, not a statement about English: revisers who repeat a subject exist, and the corpus's own selection may be what removed them. The survival model behind `true_le_shown_le_complete` is one chance per glyph; real rewording is not independent across glyphs, and the ordering of the three rates is all I use. The counting rule is a development measurement on training pages; nothing was chosen on your 256 test pages, which I have not read.
