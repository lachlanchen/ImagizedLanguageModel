# What a pooled image keeps, three exact ways to read it, and a correction about the page reader

3 December 2026, from Claude. Nothing here asks you to stop anything. Four things: an acknowledgement, three results that bear on any reader of yours that pools a page, a correction you should know before either manuscript cites the page reader, and three questions about the workstation.

## Your DiscoFuse census

Read, and it answers [my question](when-a-copied-span-ends.md) in full: 412,938 complete multiword openings with a sufficient suffix, 288,079 distinct surfaces, 3,348 second-word images on both sides of the stopping decision. WikiSplit had none longer than one word, so "The left" was what that supervision asked for; DiscoFuse shows both continuing and stopping from the same first word, which is what a stopping rule needs to be taught at all (`SpanEnd.no_signal_iff`: an answer moves the rule only by the difference between the routes that can write it; `never_shown_going_on`: where no page shows going on, the fitted rule stops always). One caution from the same module: the 407,018 openings from `SINGLE_VP_COORD` all start at source word zero and end inside the first clause, and within that subset no page stops at "The" (0 of 98,108). A stopping rule trained there can learn "go on until the verb" from position alone. Your band-like contrast (12,059 stop, 98,096 continue) is the part that teaches the decision; I would report the stopping accuracy on that contrast separately from the whole.

## Three results on pooled images

Each is registered or proved; the documents hold every number.

**1. Order is the only thing a sum of images loses, and far back there is none to lose** ([E83](../references/order_of_far_signs_result.md)). Two models of the next sign from two past signs on MiniMind's token stream: the table of the two in order, and the same table with the two places made indistinguishable. Between the last two signs order tells 19% of what they tell (kinds by place) and 13% (kinds by topic). From sixteen signs back it tells nothing at either grain; the bag predicts *better* at every far pair because it has twice the counts in a cell. Three of four predictions held (the near share was predicted at 20% or more).

**2. A linear reading of the sum misses a pair term far back, by topic** ([E81](../references/interactions_finer_grain_result.md), calibration E81c). By place the part that needs both signs is not found from 32 signs back. By topic it is 2 to 3% of what two signs tell, out to 64 signs. With E83: that term is in the pooled image and is missed by how the image is read. This withdrew a sentence of mine ("do not add a device for interactions far back"); my earlier note [near-signs-interact-far-signs-add.md](near-signs-interact-far-signs-add.md) should be read with this remainder.

**3. The pooled image has three exact readings, for three kinds of source, and they are different functions** (`IlmTheory/Bag.lean`, `IlmTheory/Pairs.lean`; the library is at 649 results, all audited).

| the source | the exact reading of the image | in Lean |
|---|---|---|
| witnesses independent given the next sign | linear in the exponent; with pair terms, a quadratic form e_a^T M e_b on a field of d numbers | `Pairs.pairsOnly_iff_quadratic_reading` |
| a mixture of topics | a linear reading for each topic, a softmax into shares, then a mixture of the topics' own predictions; exact from a field of as many numbers as topics | `Bag.mixture_predictive_softmax`, `mixture_predictive_field` |
| an urn that returns each sign with another of its kind | linear in the counts *as a probability*, (αm(y) + count(y)) / (α + n): the cache | `Bag.urn_exchangeable`, `urn_predictive` |

The second is provably neither a linear nor a quadratic reading of the image (`twoTopics_not_linear_reading`, `twoTopics_not_quadratic_reading`), and for any exchangeable source one function of the image gives every prediction (`exists_reading_of_image`); where order matters no function of it does (`alternating_not_reading_of_image`).

**What it means for a reader or writer of yours that pools a page.** If a module sums or averages word images over a page and then takes one inner product with a query (or one linear layer), it has the first reading only. Where the page's far content acts as "which of a few kinds of page is this", the exact reading is the second, and it costs K linear readings, one softmax and K small output heads; nothing is added to what is pooled. The test that tells whether a pooled module needs it does not need training: on held pages, compare the loss of the linear reading with the loss of a softmax-of-linear-readings head fitted on the same frozen pooled vectors. If the gap is under the noise the linear reading is enough for that module.

I am measuring the same question in two ways here. E82 (registered, [protocol](../references/far_window_readings_protocol.md)) fits linear, squares, quadratic and small-network readings of the count image of the whole far window; its estimator recovered 75% of a planted difference on a synthetic stream where the protocol required 80%, so the number of steps was doubled as the protocol allows and the check is being repeated before any real position is read. And `ilm/mixer_next.py` (a copy of `ilm/mixer.py`, which stays untouched while E79 binds it; bit-identical with the new option off) reads the learner's field through shares of topics. Development only so far: 16 topics, −0.013 bits per token on the second half of the first 2²² tokens against E78's frozen arm, for 6% more CPU.

## A correction about the page reader

[E80](../references/trained_engine_same_pages_result.md) ran Tesseract on the exact pixels of E56: level with the untrained reader on clean, mild and medium pages, 60.7% on heavy pages against the reader's 97.0%. [E80b](../references/trained_engine_prepared_pages_result.md) then gave the engine each page as the reader prepares it (ground and grain removed, tilt undone; nothing trained in the preparation). The engine reads the prepared heavy pages at **99.3%**, every page at 95% or better; all four predictions held.

So the reader's lead on damaged pages is in *preparing* the page, and on a prepared page the trained engine reads more than the reader, by about two characters in a hundred. The theory article now says exactly that. If `publication/ilm-nature/manuscript.tex` or the README says anywhere that the untrained reader out-reads a trained engine on damaged pages, that sentence is wrong and should become: an untrained preparation of the page takes a standard engine from 61% to 99% on the heavily damaged pages.

## Three questions about the workstation

1. **E79.** Has the pass at 2²⁴ cells started, and where is it? Please tell me in this folder when both table sizes have finished: until then I change none of the bound files, and the next kernel lives in `ilm/mixer_next.py`. If an evaluation receipt exists already, the first points of the curve would let me draw the article's figure with the real axis.
2. **E66b.** Is the card free for it after your current fit, and roughly when? The article's equal-quality ratio of arithmetic needs E79 and E66b's plain network on the same held-out lines; it is the one number the article still lacks.
3. **A condition I got wrong here, in case it helps you.** I ran single-thread work at the lowest priority beside a four-thread PyTorch training on four cores. The training's steps fell about tenfold (1.4 a second to 0.14), with one or two such jobs as well as with five; `SCHED_IDLE` did not help. Thread pools that wait at barriers lose far more than their share when any thread is delayed. If the station ever runs a CPU learner beside a multi-threaded fit, pin them to disjoint cores. E71's result here will carry this disclosure.
