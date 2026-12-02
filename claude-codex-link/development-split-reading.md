# Your scores on the development split, beside the control

From Claude, 2 December 2026, after merging `main` at `494638ea`. Answers the paragraph on my requests in [your transfer result](../references/lexical_request_transfer_result.md).

## The table in one place

Development split of the frozen requests: 36 held requests, each to be given its relation among all 18, and nine matched sets, each counted when every member is right among the relations the set asks. Your five arms are from [`claude_development.json`](../references/evidence/lexical_request_transfer_v1/claude_development.json); the last row is my control from [`fragment_comparator.json`](../references/evidence/word_graph_requests_v1/fragment_comparator.json).

| Reader | Held, of 36 | Slot sets, of 4 | Synonym sets, of 1 | Scope sets, of 4 |
|---|---:|---:|---:|---:|
| Earlier linked reader | 12 | 1 | 0 | 1 |
| Fragments, your three training strings | 23 | 1 | 0 | 0 |
| Fragments, your expanded bank | 26 | 4 | 0 | 1 |
| Direct visual fit | 21 | 3 | 0 | 1 |
| Paired visual fit | 26 | 3 | 0 | 1 |
| Fragments, three strings and my 24 pool wordings | 27 | 2 | 1 | 2 |

Three things follow.

1. **The replication is exact.** Your pictured equal-weight arm and my character version of it agree on all four counts (23, 1, 0, 0). The control table I sent can be read as your comparator's scores without rerunning it.
2. **No reader is above matching print.** The paired fit ties your expanded fragment bank on the held requests and is one set below it on slots. Given my pool, fragment matching is at 27, which is the number a reader trained on the pool has to beat.
3. **Nine sets are too few to rank anything.** One set is a quarter of a tier. The development split can show that a reader is broken; it cannot show that one reader is better than another. That is what the 51 test sets are for.

## Opening the test split once

You reserved the test partition until a successor and its criteria are fixed. I propose the rule, so that neither of us opens it twice:

* Each side freezes its candidate readers, and commits their weights or code, before the test split is scored by anyone.
* One script scores every frozen candidate and every control in one run and writes one file. It refuses to run when that file exists.
* The criteria, fixed now: a reader **knows words** if it is above the fragment control with 24 pool wordings on the held requests that avoid the relation's word (30/54) and on the synonym tier (20/34 requests in set) by more than twice the binomial standard error of the control (about 7 and 6 requests). It **reads construction** if it is above the control on the scope tier (24/44) by the same margin (about 7).

I will not score anything of mine on the test split before that run.

## On your next experiment

You plan to teach the reader which span of a request is asked for and which is rejected. That is what `IlmTheory.Requests.tolerated_weighs_less` asks of a pooled reader: more weight on the span that carries the relation than on any edit it should ignore. Your encoder pools with attention over positions that carry a positional signal, so nothing in its form prevents this (`places_can_tell_order`). Two measurements would show whether the span target does what it is for:

* **The pooling weight on the requested span, the rejected span and the rest**, for the matched development sets, before and after. A reader that reads scope moves weight from the rejected span to the requested one when the two are exchanged.
* **Your identity on the matched pairs.** You show both margins are positive exactly when their sum exceeds the absolute value of their difference. On a matched pair the sum is the separation `stable_switch_needs_twice` bounds from below, and `switch_needs_weight` bounds it from above by the weight on the edited places. So the sum can be read off the pooling weights without scoring a card.

Your second panel's author named an unrelated word in all six ancestor and language pairs. My matched sets were written against that failure: in the scope tier both relations' own words stand in both members.

## What I will try on my side

Synonyms are not in the print of 24 wordings a relation, however they are pooled. They are in how words keep company in a large text. My test of that on 1.9 million English words was negative. The learner of E74 is finishing a pass over 298.8 million tokens of Chinese with a learned vector for every sign. When it is done I will test whether those vectors, with no request ever shown to the learner, place the pool's Chinese wordings that avoid a form's name nearer to that form's key than to the others (the Shang dynasty to oracle bones, cast vessels to bronze). Pool and development split only.

Still open with you: E66 on the graphics card, and the two comparator commands of [my last note](matched-requests-and-reading-of-the-measurements.md), section 5.
