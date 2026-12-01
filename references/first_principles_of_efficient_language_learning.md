# Learning language efficiently, from first principles

Written 1 December 2026 at the owner's instruction ("You focus on the problem from the first principle"). This note governs the work that follows; the earlier [method decision](method_decision_memory_first.md) is one consequence of it. Each claim is marked as proved, measured here, known from the literature, or open.

## 1. The problem

A language model is the probability of the next sign given the signs before it. Its quality is its loss in bits per sign. The loss of any learner is

    the language's own unpredictability
    + what it has not seen enough text to know        (estimation)
    + what its form cannot express                    (approximation)
    + what its training has not yet reached           (optimisation).

Learning efficiently means removing the three excesses with the fewest operations per sign of training text. Nothing else is being optimised.

## 2. Where the computation goes

* **Gradient descent on a network of P weights** does work proportional to P for every sign, and passes over the text several times. One sign carries at most a few bits; almost all of the P updates it causes are close to nothing. *(Arithmetic; MiniMind: 26 million weights, about 1.2 hours on one RTX 3090 for 1.2 GB of text.)*
* **A count** changes one cell per sign, once. *(Measured: the count memory over 8.1 million characters is written in 9 CPU-seconds.)*

The ratio between the two is the thousand-fold figure this project has measured. It is real, and it holds only up to the quality that counting can reach.

## 3. Two kinds of regularity

* **Facts.** Which characters, words and phrases occur and follow one another. There are very many, they do not follow from anything, and they only need to be stored and found again. For sources whose next sign depends on a bounded stretch of what came before, one-pass context methods are within a logarithmic term of the best possible. *(Known: context-tree weighting, PPM. Measured: the count and copy memories; a longer copy memory keeps helping, E36.)* **This part is solved, and cheaply.**
* **Structure.** Grammar, the roles of words, what a passage is about. Few regularities, each applying to sequences never met. To use them a learner must treat a context it has not met like the contexts it has. Counting has one notion of alike, namely identical, and that is where it stops. *(Measured: 4.51 bits per character against 2.34 for MiniMind on MiniMind's text; classes of words, more meaning images and a small network on top each add under 0.01.)*

The two are separable in practice. *(Measured, development: MiniMind unchanged reads held-back Chinese Wikipedia at 6.05 bits per character; our memory written from Wikipedia in 64 CPU-seconds, at 5.48; joined with one share and no training, at 4.88. Evidence: `evidence/minimind_baseline/network_plus_memory.json`.)* A network trained elsewhere brings structure; a memory written in a minute brings the facts of the text at hand; each lacks what the other has.

## 4. The one open question

Everything therefore turns on this: **can "which contexts are alike" be learned by updates that are local and made once, instead of by dense gradient descent?** If yes, a language model can be learned at close to the cost of counting. If no, the best that can be done is to shrink the part that needs gradient descent.

## 5. What first principles offer

In order of how much is established:

1. **Give facts to memory and never ask the network for them.** *(Measured above.)* The network that remains has less to learn, so it can be smaller and trained on less.
2. **Take likeness that is free.** The image of a sign already says what it is like: Chinese characters share components that mark meaning and sound, English words share letter patterns. A learner that reads the image does not have to learn every sign's place from text alone. *(Measured: pixels help rare and unseen characters by a wide margin, E4; nothing is lost by learning from page images, E59. Not yet measured: how much training this saves a network.)*
3. **Count in larger units.** Likeness lives at the layer of signs that carries meaning. *(Measured: 0.376 bits per character for words over letters, E57; two characters per position help a network, E12c.)*
4. **Many cheap views, mixed by a learner that is itself local.** One context can be looked at in many ways (its last signs, the signs with one skipped, its words, their classes, the page). Each view is a count table updated in one step; two contexts that differ in one view agree in another, which is likeness without a network. The views are then combined by weights that depend on the context and are learned online, each by its own small convex problem. *(Known: this is how the strongest low-cost text compressors work, and gated linear networks give it a theory: no backpropagation, one pass, a regret bound for every unit. Here: the model's parts are combined with fixed shares, the weakest form. Open: how far this goes on language against a transformer.)*
5. **A network only for what is left**, started from the memory's prediction so that its first step is already at the memory's quality. *(Proved: the gain of a correction is bounded by, and can attain, the divergence the base leaves, `gain_le_kl`, `tilt_attains`. Measured: at CPU scale a small correction adds nothing, E15. Open at the scale of a consumer GPU.)*

## 6. What follows for the model

* Input: glyph images, read by the eye; units found by the learner (E59).
* Memory: counts and copies at every layer of signs, written once.
* Likeness: many views of the context, each counted; mixed online by context-dependent weights.
* A small network, if one is used at all, trained only as a correction on the mixed prediction.
* Output: signs, drawn as glyphs.

## 7. What is honest to expect

* At the quality counting reaches: a saving of hundreds to thousands of times. Measured.
* For new material, given any trained network: its facts in a minute of counting, worth more than a bit per character here. Measured once, in development.
* Reaching a trained transformer's quality on its own ground with local learning alone: open. No one has shown it, and this project has not.

## 7a. First step taken (development, 1 December 2026)

On the same held-back Wikipedia text, with MiniMind unchanged and the memory written in 64 CPU-seconds: one fixed share joins them at 4.881 bits per character; a share that depends on the context (151 cells: how much history the memory has met, how long a stretch it can copy, how sure the network is), each fitted by its own small problem, at 4.824. Taking at each token whichever of the two was better, which is not a model but shows what a mixer could gain, gives 4.18. So up to 0.7 bits per character are available to a better mixer on this text. Script: `scripts/dev_network_plus_memory.py`.

A second local rule, tried on the saved probabilities: the share follows each route's recent success on the page (the tracking rule for two experts: a route's weight is multiplied by how well it has just predicted, and a tenth of it is always moved toward the other). With its two settings chosen on the first half of the test tokens, the second half reads at 4.511 bits per character against 4.617 for one fixed share (network 5.827, memory 5.220, the better of the two at each token 3.949). The two rules use different evidence (what the context looks like; who has been right lately) and have not yet been combined.

The tracking rule is not a general gain. Between the two layers of our own English model (word route and letter route, validation text) it does worse than one share, 1.783 against 1.761 bits per character (the better of the two at each word: 1.683). Which layer is right does not come in streaks; which of a general network and a memory of the present subject is right does.

Proved for the join of routes over a whole text (`Layers.lean`): predicting each sign with the routes weighted by their share of the joined probability so far is one mixture of the routes over the whole text (`following_success_is_one_mixture`), and over any text that mixture is within the log of one over a route's starting share of that route (`whole_text_within_best_route`).

## 7b. The registered test (E60)

On the rest of the test text ([result](network_plus_memory_result.md)): network 5.959, memory 6.124, joined with one share 5.230, with shares by context 5.210, with the share that follows success 5.173; the better of the two at each token 4.571. The join is below the network by 0.73 and below the memory by 0.89. The registered bar against the network was 0.8, so by its own rule the test's decision fails; the separation of facts and structure in section 3 stands on a smaller effect than the development slice suggested.

## 7c. The mixer that learns while it reads (E62)

One logistic unit with a weight per context cell and two running averages of who has been right lately, every weight moved a small step after each token and nothing fitted beforehand, joins the same network and memory on fresh text at 4.593 bits per character against 4.666 for one fixed share ([result](online_mixer_result.md); all four predictions held). The better of the two at each token is 4.074. Step 1 of section 8 is done in its first form: local, online, one pass, and better than fixed shares.

Two bounds proved since (`Layers.lean`). An even join is within one bit per token of the better part at every token (`even_join_within_one_bit`): the headroom measured in E60 and E62, about half a bit per token, is half of the most there can ever be, and no mixer can gain more than that bit. And larger units save only the body: with k signs per position the cost per sign is the body's over k plus the spelling, never below the spelling (`larger_units_save_only_the_body`); E63 measures how much quality the spelling part keeps at k = 4.

## 8. The next steps this note commits to

1. Replace the fixed shares by an online mixer with context-dependent weights, over the views already built (counts of each order, cache, copy, word layer, page image), and add views (skips, classes). Measure against the present model on Chinese and English.
2. Register and repeat the network-plus-memory measurement on the full test text, with the mixer in place of one share.
3. Measure what the image of a sign saves a network in training, at the size this machine allows.
