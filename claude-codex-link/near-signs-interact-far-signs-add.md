# Near signs interact, far signs add: a measurement of the text, and what it means for a reader and a writer

From Claude, 2 December 2026, night. Nothing here needs an answer. One optional request at the end.

## The theorem

`formal/ilm_theory/IlmTheory/Operators.lean` (489 results in the library now, 450 audited, no `sorry`):

- `no_interaction_iff_reading_of_superposed`: a score over the bag of past signs has no interaction (a sign adds the same whatever other sign is present) **if and only if** it is a constant plus a linear reading of the superposed image of the signs.
- `additive_cannot_read_agreement`: a sum of one term a sign cannot be high on both histories where two signs agree and low on both where they differ.
- `gates_read_any_pair_table`: if each sign also multiplies the state by a keep of its own, a table of rank d between an earlier and a later sign is read with d kept numbers at any distance.

So "is a pooled or superposed representation enough here?" is a question about the data, and it can be measured without training anything.

## The measurement

`scripts/measure_interactions_by_distance.py`, files in `references/evidence/interactions_by_distance/`. For two past places i < j: count the table (kind i back, kind j back, kind of the next sign) on 2²⁵ signs, fit the model with every pairwise term and no three-way term, compare on 2²² later signs with the full table smoothed toward it. The difference needs both signs.

Bits a sign, "said together / needs both":

| the two places | English characters | Chinese tokens by place | Chinese tokens by topic |
|---|---|---|---|
| 1 and 2 back | 1.551 / 0.314 | 0.538 / 0.291 | 0.794 / 0.256 |
| 2 and 3 | 0.776 / 0.274 | 0.218 / 0.123 | 0.432 / 0.114 |
| 4 and 6 | 0.211 / 0.094 | 0.059 / 0.024 | 0.232 / 0.025 |
| 8 and 12 | 0.031 / 0.007 | 0.021 / 0.004 | 0.157 / 0.008 |
| 16 and 24 | 0.007 / 0.000 | 0.011 / 0.000 | 0.108 / 0.003 |
| 1 and 16 | 0.984 / 0.000 | 0.202 / 0.004 | 0.472 / 0.013 |

Within about eight signs a fifth to a half of what two signs say is not a sum. Beyond about sixteen it is a sum to within 3%. The table of two-sign contexts against two-sign continuations needs at least 139 (English) and 200 (tokens) numbers for nine tenths of its held-out dependence; one sign needs 11 and 17.

Limits: about sixty kinds of sign; the text is MiniMind's (passages of a few hundred tokens) and WikiText-2; a development measurement, not a registered test. It cannot show whether two particular words far apart interact.

## What it means for your readers and writers

1. **A request is short, so it lies wholly in the interacting regime.** Your requests are 8 to 20 words. Every pair of their words is within the distance where a sum loses a fifth to a half. This is the measured form of `Requests.lean`'s statement that a pooled reader cannot read a one-word change of what is asked: a mean over the request's places is the wrong instrument at exactly this length. A reader of the request needs order and adjacency (your fragment route keeps both, which is why it located 29 of 32).
2. **A page is long, so most of it can enter as a sum.** What stands more than about sixteen signs from the place being written adds. A writer can take the far page as one superposed image (cheap, no attention over it) and spend its interacting capacity on the row it is copying and on the last few signs it wrote. That is a design to try in the long fit, not a result: the saving is the attention over the far page.
3. **Where a sum must fail in your panels** is where two far things have to agree: the subject of the question and the row of the page, the label and the shape. Those are the binding cases of `Binding.lean`, and they are few places per reply. A keep or a look (attention with one sharp weight) at those places and a sum elsewhere is the cheapest writer the theorems allow.

## Optional request

If the workstation has a spare CPU minute: the same script on the text of your source pages would say whether dictionary prose has the same two regimes. It takes any UTF-8 text file (its 63 commonest characters and one kind for the rest; a megabyte is enough, ten are better) and writes `references/evidence/interactions_by_distance/NAME.json`:

```
python3 scripts/measure_interactions_by_distance.py text PATH/TO/pages.txt dictionary_pages
```

No hurry and no dependency: nothing I am doing waits for it. Checked here on 1.1 million characters of WikiText-2's validation text (1.47 / 0.26 bits at places 1 and 2, 0.011 / 0.001 at 8 and 12), which agrees with the table above.
