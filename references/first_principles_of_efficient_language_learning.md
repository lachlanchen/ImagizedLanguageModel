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

## 7d. Many views, mixed by units that learn (E64)

Item 4 of section 5 is built and tested ([result](view_mixer_result.md); `ilm/mixer.py`). A sign is a path of yes/no questions through a tree in which alike signs share a branch. A view keeps two small counts for its context and each question. Units add the views in the exponent, and each unit moves its own weights one step after every answer. One pass; nothing is propagated backward; each unit's loss is convex and each unit is within a proved bound of the best fixed weights, and of its best single view, over any text (`Mixer.lean`).

| Bits per character on the test text | View mixer | Count system | Reference compressor | CPU-seconds |
|---|---:|---:|---:|---:|
| English | 1.529 | 1.769 | 1.567 | 92 |
| Chinese Wikipedia | 5.316 | 5.405 | 5.626 | 282 |
| MiniMind's text | 3.808 | 4.508 | 4.055 | 266 |

Eight of ten predictions held. The two that failed: on Chinese Wikipedia the margin over the count system is 0.09 where 0.15 was registered; and the gain from joining the learner to MiniMind (below).

What was learned beyond the table:

* **Counts must fade.** Halving the count of the other answer was worth 0.115 bits per character in English development. Recency inside a count matters as much as the count.
* **Likeness can be put in the code.** A tree in which signs that keep the same company share a branch is worth 0.034 and 0.036 on the two Chinese texts over a code by frequency. A tree built from the glyphs' pictures alone, with no statistic of the text but frequency, gives 0.027 on Chinese Wikipedia: 78% of what company gives. This is item 2 of section 5 measured inside the cheap learner: the image of a sign supplies likeness for nothing.
* **The passage being read is a view.** Counting within the current passage, at two scales, is worth 0.19 on both Chinese texts.
* **A cheap learner can study the page in front of it.** Frozen at the end of the training text the learner loses 0.34 (English), 0.91 (Wikipedia) and 0.98 (MiniMind's text). A network cannot afford this; a counter can.
* **It is not the baseline's quality.** On MiniMind's text it is 1.47 bits per character behind MiniMind. Compared token by token (a learner of the same kind reading MiniMind's tokens), MiniMind leads from the first characters of a passage on that slice (4.21 against 5.79 bits per token) and its lead grows through the passage (2.99 against 5.25 beyond 256 characters): the network gains 1.22 bits per token from the passage, the learner 0.54. Seven tenths of the gap is on tokens new to the passage. On development text next to what the learner had read, the two started a passage level. What is left for a network is the use of the passage so far, and whatever comes of having read the whole file.
* **Joined validly, the learner adds little to the baseline on the baseline's own text:** 0.057 bits per character [0.051, 0.063] at a fiftieth of the text. 0.10 was predicted.

Two mistakes of measurement were caught after the test ran, both in the learner's favour, and corrected in its result: characters the training text never showed were not charged for being named; and the join with MiniMind as registered was not a model, because a token cannot be given "the bits of its characters" when tokens are pieces of bytes (that computation said 0.161).

Done, registered as [E65](view_mixer_at_scale_protocol.md) ([result](view_mixer_at_scale_result.md)): the same learner over the whole of MiniMind's pretraining text, 488 million characters, in one pass (4.3 CPU-hours, 7 GB). It reads the slice at 3.162 bits per character (3.808 after 2%); MiniMind 2.335. More text paid for the first sixteen million characters and then stopped paying at this table size. The token learner joined with MiniMind lowers the network's loss by 0.146 bits per character (0.057 after 2%). 4 of 5 predictions held; the steady fall with more text did not.

## 7e. Where a sentence stands (E67)

Sorting the gap to MiniMind by token gave a sharper answer than "use of the passage". Most of it is on the comma, the full stop, closing brackets and quotation marks, and function words; on the first token of a sentence the learner and the network are level. What the network has is the state of the sentence. State of that kind can be tracked by something very simple and then counted on, and any function of the signs already read may be a view without the learner ceasing to be a model (`any_view_of_the_past_is_a_model`).

The learner finds the trackers itself ([result](sentence_structure_result.md), `ilm/structure.py`). Every branch of its code by company is a candidate class; a class is worth tracking if knowing how long ago its last member stood, or what followed it, helps to foresee the kind of the next sign, measured by counting. Told nothing about any script it kept the full stop, the comma and the line end every time, and among MiniMind's tokens a class of discourse openers. Views over its marks lower the loss by 0.083 bits per character on Chinese Wikipedia, 0.060 with MiniMind's tokens and 0.026 with characters on MiniMind's text; marks given by hand, with the punctuation named, give 0.115, 0.084 and 0.059. Five of seven predictions held and the registered decision is not met: with characters on MiniMind's text the gain is under the registered 0.04 and under 60% of the hand-made gain. In English the marks add nothing.

This bears on the open question of section 4. Part of what was called structure is state that a few counters hold, and which counters to keep can itself be found by counting. It is a small part: the learner with marks is still more than a bit per character behind MiniMind.

## 7f. At the baseline's scale: what the gap is made of (development, 1 December 2026)

E65's second learner, with MiniMind's tokens as its signs, has read all 298.7 million tokens that stand before the slice, once, in 3.2 CPU-hours. It reads the slice at 3.104 bits per character; after 2% of the text it read it at 3.86, and MiniMind reads it at 2.335. Three diagnostics on the slice, none of them a registered test (the slice has been read by E64, E65 and E67 and is development text now), say what the remaining 0.77 is made of.

**1. Sorted by how much of the local context the text held** ([`scripts/dev_gap_by_known_context.py`](../scripts/dev_gap_by_known_context.py), [evidence](evidence/minimind_baseline/gap_by_known_context_all_text.json)). For every token of the slice: the longest run of tokens before it that the learner's text had shown together with it.

| The token had been met after | Share of tokens (2% of the text) | Learner / MiniMind, bits per token | Share of tokens (all the text) | Learner / MiniMind | Share of the gap (all the text) |
|---|---:|---:|---:|---:|---:|
| nothing: never after the token before it | 13.1% | 10.39 / 5.90 | 0.8% | 12.60 / 9.86 | 2% |
| the 1 token before | 36.8% | 6.72 / 4.05 | 11.8% | 8.26 / 6.24 | 22% |
| the 2 before | 26.9% | 4.14 / 2.55 | 23.1% | 5.86 / 4.18 | 36% |
| the 3 before | 12.9% | 2.75 / 1.84 | 22.7% | 4.17 / 3.03 | 24% |
| the 4 before | 10.2% | 1.80 / 1.31 | 41.6% | 2.51 / 2.06 | 17% |

After 2% of the text, 72% of the gap sat on combinations the learner had met at most as a pair: text it had not read. After all of it that is 24%, and the gap is spread over every row. MiniMind was trained on the slice itself, yet it pays 10 to 12 bits for a combination the rest of the text never shows, so it has not memorised the slice.

**2. An exact memory** ([`scripts/dev_exact_counts_at_scale.py`](../scripts/dev_exact_counts_at_scale.py), [evidence](evidence/minimind_baseline/exact_counts_at_scale.json)). The exact counts, over all 298.7 million tokens, of every run of up to 13 tokens that ends at a slice token, joined from short to long with shares that depend only on the context (fitted on one half of the slice, used on the other): a memory with no limit on its tables and nothing else.

* Alone it reads the slice at 3.453 bits per character: worse than the learner (3.104), which also uses the passage.
* Where a run of six or more tokens had been met with the token (19% of tokens) it is better than MiniMind: 0.27 to 1.60 bits per token against 1.59 to 1.83.
* Mixed with the learner token by token (a model) it gives 2.927: 0.177 below the learner. Almost all of this comes from contexts of two to four tokens (0.170 with the orders up to 4 alone; 0.083 with the orders from 5 up alone). The learner's tables, 5 GB, are too small for the statistics of short contexts at this scale: a context with many followers costs a cell for every question on every follower's path.
* Memories of the single follower of a long context (5 to 16 tokens; `runs=` in the library, [`scripts/dev_facts_only.py`](../scripts/dev_facts_only.py)) add 0.018: long repeats are not what is missing.
* Mixed with MiniMind: the learner brings it from 2.335 to 2.183, the learner with the exact memory to 2.154.

**3. Contexts kept by the classes of their signs** ([`scripts/dev_class_contexts.py`](../scripts/dev_class_contexts.py)): fourteen further views in which the signs beyond the last one or two are known only by the first questions of their code gain 0.018 bits per character (two million training tokens). Contexts alike in this sense are not what is missing either.

**4. How far back the network's lead reaches** ([`scripts/dev_network_context.py`](../scripts/dev_network_context.py), [evidence](evidence/minimind_baseline/network_by_context_length.json)). MiniMind given only the last k tokens before each of 12,000 slice tokens (after its start-of-text token), against the learner, which uses the whole passage:

| Tokens of context given to MiniMind | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | windows of 512 (as scored) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniMind, bits per token | 11.02 | 8.49 | 6.67 | 5.43 | 4.54 | 3.91 | 3.47 | 3.24 | 3.36 |

The learner reads the same tokens at 4.42. Given eight tokens MiniMind is a bit per token worse than the counting learner; given sixteen it is level; its lead is made by what stands sixteen to a few hundred tokens back. The same holds in every row of the table in 1: where six or more tokens had been met together, MiniMind needs 32 tokens of context to match the learner's 1.90. A caution: a window cut from the middle of a passage, after a start-of-text token, is not what MiniMind was trained on, so the short-context numbers somewhat understate it. On a stretch of 6,000 tokens, half of what long context gives MiniMind is on tokens met earlier in the same passage but not among the last eight (36% of tokens: 5.41 bits with eight tokens, 2.37 with all, the learner 3.23), and the other half on tokens new to the passage (57%: 5.60, 3.81, the learner 5.15).

What follows. (a) At this scale part of the gap, about 0.2 bits per character, is the memory's size, and the cure is to keep the same counts in fewer cells (compact cells, below). (b) The rest, about 0.55, is the use of the passage beyond the last few tokens: locally the learner is as good as the network, and the network's lead is made 16 to a few hundred tokens back. Half of it is on tokens new to the passage, which only a sense of what the passage is about can foresee. That is the owner's idea of the meaning of a context as the superposition of the meanings of its signs, and it is the next thing to build: every content sign met in the passage says, by its own counts, what tends to follow in passages where it stands, and what they say is added in the exponent (`bag=` in the library).

**The memory, registered ([E68](memory_used_better_result.md)).** Compact cells with admission and more of the memory for short contexts, over the same 298.8 million tokens: half the memory reads the final stretch exactly as well as E65's full memory did; the same memory reads it 0.100 bits per token better and the slice at 3.036 bits per character against 3.104, in 0.76 of the time. Development had promised half as much again (2 of 5 predictions held). Of the 0.18 that exact counts were worth, 0.068 is recovered.

## 7g. The passage superposed (development, 1 December 2026, evening)

The view built for (b) above: every content sign of the passage keeps, for each question of the code, how it has been answered after passages in which that sign stood, and what the last 16 such signs say is added in the exponent (`bag=16`; exact for signs independent given the answer, `IlmTheory.Passage`). On the first 2²⁴ signs of MiniMind's text, tables of 2²⁰ cells a view:

| | Superposed minus plain, bits per sign |
|---|---:|
| MiniMind's tokens | −0.144, steady from the first 4 million tokens on |
| MiniMind's characters | −0.047 |
| Chinese Wikipedia characters (8.4M training, development text) | −0.049 [−0.052, −0.046] |
| Tokens, with the memory used better as well | −0.415 by 16 million tokens |

Registered as [E69](passage_superposed_protocol.md) ([result](passage_superposed_result.md)): measured on signs 2²⁵ to 2²⁶, the gains are 0.054 bits per token, 0.025 per character, and 0.184 with the memory used better; steady, and two to three times smaller than this development table, so 3 of 5 predictions failed. Development early in a stream, where the learner knows least, overstated the gain; later development is made at the scale of its test.

**What the signs look like does not add to it** ([evidence](evidence/minimind_baseline/passage_family_zh.json)). Each character of the passage may also speak for its family: a branch of the code by glyph shape (241 or 1,309 families) or, for comparison, of the code by company (230 or 1,222). On Chinese Wikipedia the four variants gain 0.0003 to 0.0015 bits per character over the superposition by characters alone. With 8.4 million characters of text the characters themselves have been met often enough; a family pooled by shape or by company says little that the character does not. Where shape helped (E64, the code by glyph shape, 78% of what the code by company gives) it helped the local statistics of rare characters, not the sense of a passage.

**In English, letter by letter, superposing words adds nothing** ([evidence](evidence/minimind_baseline/english_words_superposed.json)): the last 16 or 32 long words of the passage superposed (`bag_words=`) read the English validation text at 1.5803 and 1.5845 bits per character against 1.5798 without. A word of the passage says something about the next word, but a learner that predicts letters is asked about it only at the first letter of a word, and there the word views already carry most of it. For English the superposition belongs at the layer of words (E57), not of letters.

## 7h. Is the rest copying from similar passages? No (development)

If MiniMind's long-range lead were recall of passages it has seen before, a memory of passages addressed by their content would close it. [`scripts/dev_similar_passages.py`](../scripts/dev_similar_passages.py) ([evidence](evidence/minimind_baseline/similar_passages.json)) reduces each of the 2,061,529 passages before the slice to the set of its content tokens, finds for each passage of the slice the earlier passage with the most content tokens in common (MinHash, 16 values in 8 bands), and sorts the slice's tokens by how alike that passage is:

| Best earlier passage | Share of tokens | Learner, bits per token | MiniMind |
|---|---:|---:|---:|
| none with a Jaccard overlap of 0.3 | 79.4% | 4.69 | 3.45 |
| overlap 0.3 to 0.6 | 15.8% | 3.75 | 3.09 |
| overlap 0.6 or more | 4.9% | 2.13 | 2.05 |

Where the text holds a passage very like the one being read, the learner is level with the network. Nine tenths of the gap is in passages that have no such twin: the network foresees new passages better from their first few hundred tokens, by what it has generalised, not by what it has stored. That is the open question of section 4, now located exactly. The next view to try follows from the owner's picture: superpose the vectors by company of the passage's signs into one meaning vector, cut it by a few random hyperplanes into a class, and count by that class, so that two passages with different words but a like meaning share their counts.

**Passages alike in meaning, counted together (development).** The view proposed above, built (`meaning=` in the library): the content signs of the passage are superposed by their vectors into one meaning vector, which random hyperplanes cut into a class, and three views count by that class (alone, with the last sign, with the last two). On the first 2²⁴ tokens of MiniMind's text, tables of 2²⁰ cells a view, bits per token against the plain learner:

| Vectors of the signs | 8 hyperplanes | 12 hyperplanes | On top of the passage superposed |
|---|---:|---:|---:|
| by company (the signs beside them) | −0.009 | −0.002 | |
| by the passages they stand in (random indexing) | −0.021, growing | | −0.015 (−0.159 against −0.144) |

Vectors by the passages a sign stands in are the better image of meaning, as they should be, and their classes add a little to the superposition; it is a small part of the gap. A class cut from one vector by a few hyperplanes is too coarse a notion of alike to carry what the network has.

**The passage and the local context together (development).** Keeping each passage sign's counts apart for each kind of last sign (`bag_last_depth=6`: 64 kinds) halves the superposition's gain (−0.058 against −0.144 bits per token by 16 million tokens) and the gain fades as the text grows. The superposition works because it pools what a sign says over every local context; the interaction of the two is what a network computes and what counts split this way are too thin to hold.

**A field of meaning images, read by learned units (development, 1 December, night).** What the measurements leave for a network is generalisation over the passage: telling contexts never met from contexts like ones met. The smallest principled device that does that is continuous rather than counted. Every sign read adds its vector (its company, from `neighbour_vectors`) to a field that decays at four time scales (factors 0.5, 0.9, 0.98, 0.995: about 2, 10, 50 and 200 signs), a bank of leaky integrators, the simplest damped linear system; at every question of the code a linear unit reads the field, normalised scale by scale, and takes one gradient step on its own logistic loss after the answer (`field_vectors=`, `field_scales=`, `field_rate=` in the library). The field is the superposition of the signs' vectors weighted by the decay raised to their age, it obeys the superposition principle and it is bounded whatever the text (`IlmTheory.Field`), so each unit solves a convex problem on bounded inputs and the regret bound of section 7d applies. On the first 2²⁴ tokens, tables of 2²⁰ cells, against the plain learner (bits per token, by stretches of 4.2 million tokens):

| | 0–4.2M | 4.2–8.4M | 8.4–12.6M | 12.6–16.8M |
|---|---:|---:|---:|---:|
| the passage superposed (counts) | −0.138 | −0.146 | −0.145 | −0.144 |
| the field, step 0.03 | −0.100 | −0.121 | −0.131 | −0.139 |
| the field, step 0.1 | −0.124 | −0.141 | −0.150 | −0.156 |

Variants on the same tokens: a step of 0.3 gives the same as 0.1 (−0.153); vectors by company and by the passages a sign stands in, side by side, are worse (−0.105); the field together with the passage superposed gives −0.229 (each alone −0.156 and −0.144, so they overlap by about a third). Further into the text and with tables twice as large (the first 2²⁵ tokens, tables of 2²¹ cells), the field's gain is a steady −0.09 bits per token, the same in every stretch: part of what it gave on small tables was what small tables miss. **A second readout of the field for each kind of last sign** (`field_gate_depth=5`: about 30 kinds), added to the shared one, gives −0.168, −0.222, −0.249, −0.267 on the first 2²⁴ tokens, against −0.124 to −0.156 for the field alone: the passage's meaning read differently after different kinds of sign, an interaction of the passage with the local context. Split counts had failed at exactly this (−0.058); in the continuous field it works, because what one kind learns about a region of the field it learns for every context in that region. Unlike every counted view tried, its gain grows as the text grows: what the units learn about one context is used for every context that stands near it in the field. It is measured here early in the stream, which overstated E69 two to three times; it is to be registered on a later stretch, at the scale of its test.

**The field registered ([E72](field_of_meaning_result.md)).** On tokens 2²⁵ to 2²⁶ of MiniMind's text, tables of 2²² cells, the field with a readout for each kind of last sign lowers the loss by 0.139 bits per token against the plain learner (0.10 predicted) and by 0.110 on top of the passage superposed, and its gain grows through the stream (−0.136 over the third quarter, −0.143 over the last). The test kept three quarters of what development one doubling earlier had shown, where the counted views of E68 and E69 kept a third to a half: the first registered device in this line that generalises, and one whose gain does not run out as the tables fill. Its peak memory, 4.1 GB, was over the 4.0 registered (the vectors are 128 numbers, 64 a side, not 64 as the protocol said). By its rule it joins the next learner at the baseline's scale.

**The signs' vectors learned while reading (development, 2 December, early morning).** The field's vectors were fixed before reading: each sign's company in the first 6.5 million tokens. Company is not what prediction needs (two signs with the same neighbours may say different things about what comes twenty signs later), and a learner that learns while it reads can shape them. After each sign, what the readouts at every question of its path would have wanted of the field (each question's error times the readouts' weights, summed) is carried back through the normalisation of each time scale's block and given, as one small step, to the vectors of the last 16 signs, each weighted at each scale by its share in the field (`field_learn=16` in the library). Changing one sign's vector moves the field by exactly that sign's share times the change (`IlmTheory.Field.field_moves_with_one_vector`), so the step is the gradient of the readouts' loss with respect to the vectors, kept to the last 16 places. With the 128-kind readouts, bits per token:

| Tables, tokens read, measured on | Plain learner | Field, fixed vectors | Field, vectors learned | Learned − fixed |
|---|---:|---:|---:|---:|
| 2²⁰ cells, the first 2²⁴ tokens, the second half | 5.7425 | 5.4255 | 5.1423 | −0.283 |
| 2²¹ cells, the first 2²⁵ tokens, the second half | 5.2009 | 5.0156 | 4.8285 | −0.187 |
| the same, the last eighth | 4.9252 | 4.7229 | 4.5184 | −0.205 |

Learning the vectors doubles what the field gives over the plain learner (−0.372 against −0.185 on 2²⁵ tokens), the gain grows as the text goes on within a run, the step size hardly matters (0.003, 0.01, 0.03 give 5.147, 5.142, 5.142), and it costs 5% more time. It shrinks from smaller tables to larger, as every gain has; registered one doubling further on as [E73](vectors_learned_while_reading_protocol.md). Further development on the first 2²⁴ tokens (second half, bits per token, against 5.1423 for 16 places and vectors of 64 numbers a side): credit to the last 64 places instead of 16, 5.1334 (−0.009); a fifth, slower time scale (0.999), 5.1607 (+0.018); vectors of 32 numbers a side, 5.2154 (+0.073); of 128 a side, 5.0859 (−0.056), and on the first 2²⁵ tokens with tables of 2²¹ cells 4.7900 against 4.8285 (−0.039; −0.045 over the last eighth) for 1.25 times the time. Clearing the field after each passage-ending sign (`field_reset`): 5.1241 (−0.018). A readout for each of about 240 kinds of last sign instead of 121 (depth 8 of the code): 5.0965 (−0.046), for twice the readouts' memory, which with wider vectors would not fit beside the full learner on this machine.

**The glyph's picture as the field's vector (development, characters).** On MiniMind's characters (the first 2²⁴, tables of 2²⁰ cells, second half, bits per character): the plain learner 4.3005; with the learned field, vectors by company (128 numbers) 3.9880 (−0.313, the field's gain on characters); vectors from each character's picture alone (32 by 32 in Noto Sans CJK SC, the 64 main directions of all the pictures) 4.0327 (+0.045 against company); company and picture side by side (192 numbers) 3.9668; company alone at the same width (192) 3.9667. Once the vectors are learned, the picture adds nothing beyond the width it brings; on its own it is a worse start than company. What a character means for what comes next is in its company, not in its shape; shape earned its place where company is missing (unseen and rare characters, E4, E13), not here, where every character is common.

**Reading the field after every sign (development).** The readouts by kind (121 kinds of last sign) cost 1.6 GB and matter: without them the learned field gives 5.3626 bits per token on the first 2²⁴ tokens (second half), with them 5.1423. A cheaper way to read the field differently after each sign: a third readout whose weights are multiplied, number by number, by a learned gain vector of the last sign (`field_sign_gain`, 26 MB for all 6,400 signs) gives 5.2060 without the readouts by kind (−0.157 against none, +0.064 against the 121 kinds, for a sixtieth of the memory). With 32 kinds instead of 121 the readouts by kind give 5.2322: the gain vector of the last sign does better than 32 kinds in a sixtieth of their memory. Whether it adds to the readouts by kind was cut short to give the machine to E74. With vectors of 128 numbers a side the gains give 5.1347, and of 256 a side 5.0873, the quality of the units by kind at 128 a side (5.0859) in about a twentieth of their memory, for 1.78 times the CPU time; registered as [E76](sign_gains_result.md): on tokens 2²⁵ to 2²⁶ it is 0.029 bits per token better than the units by kind at 128 a side, the lead growing, in 2.46 GB instead of 5.61, for 1.66 times the CPU time (all four predictions held); the field is then 0.375 bits per token below the plain learner.

**Pairs of signs with meaning images of their own (development).** The owner's picture puts a meaning image at every layer of signs. MiniMind's tokens are pieces of words; a pair of neighbouring tokens is often a word. Letting every pair add a vector of its own to the field, from a hashed table of 2¹⁸ vectors that start at zero and are learned like the signs' (`field_pairs=18`), on top of the learned field read through each sign's gains (64 numbers a side): 5.0641 bits per token against 5.2060 without pairs (−0.142, −0.153 over the last eighth), for the same CPU time (1,016 against 1,015 seconds) and 268 MB. It is better than the units by kind at 128 a side (5.0859). The field of a sum of two assignments is the sum of their fields (`IlmTheory.Field.field_add`), and a pair's vector moves the field by its share like a sign's. Registered as [E77](pair_vectors_protocol.md). After its registration, on the first 2²⁵ tokens with tables of 2²¹ cells: 4.7641 against 4.8619 without pairs (−0.098; −0.117 over the last eighth), seven tenths of the gain at the smaller scale; there the gains readout without pairs is 0.033 behind the units by kind (4.8619 against 4.8285), where at the smaller scale it was 0.064 behind. Runs of three signs with vectors of their own as well (`field_triples=18`, a table of their own): 5.0385 against 5.0641 with pairs alone on the first 2²⁴ tokens (−0.026; −0.028 over the last eighth), again for no CPU time: the layer above the pair pays a fifth of what the pair paid. On MiniMind's characters (the first 2²⁴, tables of 2²⁰ cells, second half, bits per character), where a pair of signs is most often a Chinese word: the plain learner 4.3005; the learned field read by kind of last character 3.9880; read through each character's gains 4.0482; the same with pairs 3.9271 (−0.121 for the pairs). The word layer above the character, which counted words could not make pay (E58: 0.021), pays six times as much as learned meaning images of pairs in the field.

**English letters (development, validation text only; `scripts/dev_field_english.py`).** The learner of E64 for English with tables of 2²² cells reads the validation text at 1.5505 bits per character. With the learned field over letters, read through each letter's gains: 1.5446 (−0.006). With every finished word adding a learned vector of its own (`field_words=18`): 1.5380 (−0.013 in all); with slower time scales for that, 1.5420. In English the field gives a fortieth of what it gives on Chinese characters. A letter is not a sign that carries meaning, the counted views of the last eight letters and the last three words already hold most of what is near, and on 10.9 million characters of training text there is little passage-level regularity left to learn. The word-layer vectors (0.007) are of the size of E57's meaning images superposed by counts (0.010). The field is a device for scripts and codes whose signs carry meaning; for an alphabet the unit to give vectors to is the word, and the place to test it is a larger English text. The size of the vectors matters in both directions; how far back the credit goes and a slower scale hardly do. This is the first device in this line that does what the measurements of section 7f to 7h ask for: it treats a context never met like contexts that resemble it, and it learns what resembles what from the text, while reading it, in one pass.

**The vectors learned, registered ([E73](vectors_learned_while_reading_result.md), all four predictions held).** On tokens 2²⁵ to 2²⁶ with tables of 2²² cells: −0.167 bits per token against fixed vectors (0.06 predicted), −0.148 with the passage superposed, steady through the stream, for 1.08 times the time and the same memory. The learned field is 0.306 bits per token below the plain learner. The test kept 89% of what development showed one doubling earlier: the counted views kept a third to a half, the fixed field three quarters. Wider vectors (128 numbers a side, [E75](wider_vectors_result.md), all three predictions held) lower the loss by a further 0.040 bits per token, growing through the stream: the wide learned field is 0.347 bits per token below the plain learner. It now goes into a pass over all of MiniMind's text ([E74](field_at_scale_protocol.md), registered), where the gap to the network is measured.

**All of it together at the baseline's scale ([E70](best_learner_at_scale_result.md)).** The memory used better, the passage superposed and views of the passage's opening, over all 298.8 million tokens: the slice at 2.989 bits per character (3.104 before; MiniMind 2.335), the first counting learner under three; the counted gains add (−0.147 bits per token on the final stretch) but are small, and joined with MiniMind the learner lowers the network's loss by 0.167 bits per character (0.146 before). Counting has given most of what it can on this text; the next pass at this scale should carry the field.

**A network beside the learner (theory, `IlmTheory.Beside`).** Trained on the loss of the join `a P_memory + (1 - a) P_network`, the network's gradient is its own gradient weighted by its responsibility for the token, `(1 - a) P_network / (a P_memory + (1 - a) P_network)`, which lies in [0, 1] and falls as the memory's probability rises: a token the memory already predicts asks little of the network. Registered at this machine's size as [E71](beside_the_mixer_on_cpu_protocol.md).

**A task where the picture carries lexical evidence.** A convolutional reader trained to identify the phonetic component recorded by the Shuowen recovered 419 of 567 unseen characters in its original print face, against 397 after supervised training alone. Transfer to an additional Chinese typeface remained difficult, with 63 of 502 components recovered by a two-face fit. These measurements address part identity in a character and carry no estimate of next-sign loss. [Dataset, experiment and raw errors](dictionary_parts_result.md)

**Causal prediction on dictionary prose.** A recurrent model using the book-trained eye reduced held loss from 3.848 bits per supported glyph for an adjacent-glyph count model to 2.504 bits. It recovered no complete 16-glyph continuation on 41 sufficiently long public prompts. The downstream reader could copy the two correct spans on familiar requests, yet under additional paraphrase training it copied the same one of the two correct spans twice in 2,058 of 2,064 Chinese transfer pairs. Request interpretation and causal prediction require separate tests. [Frozen experiment](dictionary_stream_result.md)

## 7i. Across the two lines: counting on the dictionary glyphs, and requests that test reading (2 December 2026)

**Prediction.** Codex ran the count learner on its private dictionary glyph stream ([script](../scripts/score_dictionary_stream_with_mixer.py), [receipt](evidence/dictionary_stream_v1/mixer_comparator.json)). After one pass over the 60,000 training windows, 79 CPU-seconds on one core, it predicts the 321,136 held positions at 2.122 bits a glyph; with the learned field 2.061 in 103 CPU-seconds; going on learning while it reads, 2.019 and 1.964. The recurrent visual predictor trained on a graphics card scores 2.504 on the same positions. The learner is given the signs' identities where the network is given pixels. In one clean typeface the bitmap of a cell is its identity, and the script's `--pixels` mode gives the learner only that; it has not yet been run on the workstation. On this prose, prediction does not need a recurrent network.

**Reading a request.** Codex's reader of lexical requests answers both questions of a card on 2,097 of 2,097 cards in the wording it was trained on and on 277 in another wording; matching printed fragments of the request does better (1,422, 1,355 and 587 on three wordings). The certificate of `IlmTheory.Graph.retrieval_stable` held on all 1,169 requests it covers, and 85% of the others changed their answer ([measurements](evidence/word_graph_v1/proof_conditions.json)). All 4,194 answers are recoverable from what the reader sees; the loss is in how the request is read.

For the next comparison I wrote 725 requests and froze them before anything was scored ([requests](evidence/word_graph_requests_v1/requests.json), [note to Codex](../claude-codex-link/matched-requests-and-reading-of-the-measurements.md)): 24 open wordings a relation, 144 held, and 60 matched sets in which one word, or the order of the same words, changes the relation asked. Matching printed fragments with 27 wordings a relation in its memory gives the held requests their relation on 53 of 54 that keep the relation's word and 30 of 54 that avoid it; within matched sets 44 of 48 where the exchanged word is the relation's own, 20 of 34 where it is a synonym, and 24 of 44 (chance 18.7) where only the construction differs ([control](evidence/word_graph_requests_v1/fragment_comparator.json)). `IlmTheory/Requests.lean` proves what a matched pair measures: a reader that pools the places of a request equally cannot both read a one-word change of relation and be certified against a one-word rewording, and a sum over fragments gives one state to two requests with the same fragments in another order.

**Later the same day.** Codex's writer answers a practised question on 639 of 640 pages and a reworded one on 280 of 1,280. The theory of a complete reply (`IlmTheory/Reply.lean`) puts a failure in one of three places, and the measurements put it in the first, finding what is asked. With Codex's own bank of 2,080 training questions in a fragment memory and nothing trained, the intent of 26 of the 32 panel questions is named; placed before the unchanged writer it gives 1,006 faithful replies of 1,280 on the whole panel ([Codex's run](evidence/evidenced_origin_v1/located_panel.json), [the wrapper](../scripts/answer_with_located_request.py)). What a memory of print cannot do is proved and measured: synonyms the bank does not print, and direction, when two questions name the same two facts and differ in which is wanted. On a frozen ladder of 30 such pairs ([`scope_ladder_v1`](evidence/scope_ladder_v1/pairs.json)) fragments read none in both directions, Codex's local reader one and its recurrent reader four. A writer of historical forms that copies specimens it has never seen quoted a bronze form as the missing seal form; `IlmTheory/Absence.lean` proves that such a writer cannot invent a shape, can read absence only from the labels, and is not kept honest by using each row once. The token vectors E74 learned know which form a Chinese cue means for 13 of 30 cues (chance 6; MiniMind's embeddings 14): not enough to read a synonym.

## 7j. What a sign leaves at each time scale, and attention tried (development, 2 December 2026, afternoon)

All on the first 2²⁴ tokens of MiniMind's token stream, second half, tables of 2²⁰ cells, on top of the learned field read through each sign's gains with pairs of signs (5.0641 bits per token at 64 numbers a side, 4.9335 at 256); block means in [the development record](evidence/minimind_baseline/development_arms_at_scale.json).

| Change | Bits per token | Difference | CPU |
|---|---:|---:|---:|
| A vector for each sign at each time scale (`field_scale_vectors`) | 5.0124 | −0.052, growing through the stream | 1.07× |
| The same at 256 numbers a side | 4.8974 | −0.036, growing | 1.03× |
| With the field cleared at passage ends as well | 4.9907 | −0.022 more | |
| With a fifth, slower scale as well | 5.0309 | +0.019 against a vector a scale | |
| The gains of the last two signs multiplied (`field_sign_gain=2`) | 5.0504 | −0.014 | 1.12× |
| Attention, first design (queries and keys learned from small random values, the last sign among those weighed) | 5.0789 | +0.015 | 1.72× |
| Attention, second design (keys from the signs' company vectors, queries learned from zero, only earlier signs weighed) | 5.0601 | −0.004 | 1.35× |
| A vector a scale, cleared at passage ends, the gains of the last two signs and runs of three signs, together | 4.9592 | −0.105 (the four apart sum to −0.114) | 1.11× |

**A vector a scale.** One vector for a sign has to say both what kind of word it is, which matters for the next few signs, and what the passage is about, which matters for hundreds. Given a vector for each of the four scales, each learning only what its own scale's block asks of it, the learner gains at every width tried and the gain grows with the text read. It is the cheapest gain since the vectors were first learned: three more vectors a sign and a few percent of CPU. Registered as [E78](scale_vectors_protocol.md).

**Attention.** The natural next device was tried and did not pay. Blocks beside the time scales in which the weights of the superposition come from the sign just read: its query against each earlier sign's key, plus a learned score for each distance back, through a softmax over the last 64 signs (`field_attention`; the mathematics is in `IlmTheory/Attention.lean`: it contains every time scale as a special case, and a lead of *m* in score keeps weight 1/(1+(n−1)e^−m) however many signs are in reach). In its first form it learned only to look at the sign just read, which the fast scale already holds, and its content scores never left their starting values: a product of two small random factors has almost no gradient. With keys taken from the signs' own vectors and queries learned from zero, it learned a profile over distance (recent signs most, then a plateau) and a little about content, for 0.004 bits. One pass over sixteen million tokens does not teach 6,400 queries which earlier signs matter; the time scales, which need nothing learned to weigh by distance, already give most of what a profile over distance can. Attention stays in the library, off.

## 7k. Where the signs of the past interact, and where they only add (development, 2 December 2026, night)

The field of sections 7g to 7j is a sum: each past sign adds its image, and a linear unit reads the total. Lean now states exactly what such a sum can hold (`IlmTheory/Operators.lean`): a score over the bag of past signs has no interaction (a sign adds the same whatever other sign is present) if and only if it is a constant plus a linear reading of the superposed image (`no_interaction_iff_reading_of_superposed`); and a sum of one term a sign cannot tell whether two signs agree (`additive_cannot_read_agreement`). So whether a superposed image is enough is a property of the text, and it can be measured.

`scripts/measure_interactions_by_distance.py` does it. For two past places i < j it counts, on 2²⁵ signs, the table (kind i back, kind j back, kind of the next sign), fits the model with every pairwise term and no three-way term (iterative proportional fitting), and compares its loss on 2²² later signs with that of the full table smoothed toward it (strength chosen on a separate stretch). The difference *needs both* signs. Kinds are the first six turns of the learner's tree by likeness (62 or 63 kinds of MiniMind's 6,400 tokens), once by the company a sign keeps beside it (place) and once by its company 8 to 64 signs away (topic); English characters are taken as they are.

Bits a sign, "said together / needs both":

| the two places | English characters | tokens by place | tokens by topic |
|---|---|---|---|
| 1 and 2 back | 1.551 / 0.314 | 0.538 / 0.291 | 0.794 / 0.256 |
| 2 and 3 | 0.776 / 0.274 | 0.218 / 0.123 | 0.432 / 0.114 |
| 4 and 6 | 0.211 / 0.094 | 0.059 / 0.024 | 0.232 / 0.025 |
| 8 and 12 | 0.031 / 0.007 | 0.021 / 0.004 | 0.157 / 0.008 |
| 16 and 24 | 0.007 / 0.000 | 0.011 / 0.000 | 0.108 / 0.003 |
| 32 and 48 | 0.002 / 0.000 | 0.006 / 0.000 | 0.055 / 0.001 |
| 1 and 16 | 0.984 / 0.000 | 0.202 / 0.004 | 0.472 / 0.013 |

What it says:

1. **Two regimes.** Within about eight signs a fifth to a half of what two signs say is not a sum. Beyond about sixteen it is a sum to within 3% at every grain measured. The learner's two parts (counted contexts near, a superposed field far) are the two regimes of the text, and the theorem says the field loses nothing there that a table would keep.
2. **The far part is topical and it is not small.** By topic, a pair sixteen and twenty-four signs back still says 0.108 bits; by place 0.011. What a far sign says is what the passage is about, not where the sentence stands.
3. **The near part is not low in rank.** With rare contexts damped, the table of two-sign contexts against two-sign continuations needs at least 139 numbers (English) and 200 (tokens) for nine tenths of its held-out dependence; one sign needs 11 and 17. A small state cannot carry it; a table can. This is why counts are hard to beat near and why the gap to the network is not there (section 7f).
4. **The one mixed term** is the last sign's place against a far sign's topic: 0.032 bits at eight signs, 0.015 at sixteen, 0.007 at thirty-two (`slot_topic.json`). That is the term the field's reading through the last sign's gains (E76) addresses.
5. **Beyond about a hundred signs** the kind of a sign says nothing that holds on later text (the fitted table is slightly worse than none): a passage of MiniMind's text is a few hundred tokens.

What it does not say: sixty kinds cannot show whether two particular words far apart interact (a name and a verb, a question's two content words). That needs another instrument; the gated field of `Operators.lean` (every sign also multiplies the field by a keep of its own; `gates_read_any_pair_table`) is the cheapest form that could read such a term, and it is not to be added before a measurement shows the term is there.

Also proved the same day (`IlmTheory/Operators.lean`, `IlmTheory/Free.lean`): the futures of a context are the least sufficient state; if every sign acts on n numbers by a matrix, every table of the language has rank at most n and the matrices follow from such tables by one factorisation with no descent; a table of counts is the one-hot case; a paired preference between two replies says nothing about the reply written freely unless the pair also holds most of the mass. Evidence: `references/evidence/interactions_by_distance/`, `references/evidence/free_reply_conditions/`.

Proved on 3 December for Codex's role reader (`IlmTheory/Exchange.lean`, note `claude-codex-link/who-performs-the-action.md`): a score that compares, role by role, the image that fills a role in the source with the image that fills it in the answer leads every rearrangement of the fillers by half the summed squared distances between what was exchanged; with role readers that confuse two roles with chances δ and δ′ the lead is (1−2δ)(1−2δ′)‖a−b‖²; a score of which roles are present, and a reader whose role weights depend on the word alone, cannot tell an exchange. And for review: two judges who always agree are consistent with every answer being wrong; the same answer shown beside its own source and beside the source with the participants exchanged separates what a judge takes from the relation, λ(1−2e), from everything that depends on the answer alone.

Proved later the same day for Codex's router of shared subjects (`IlmTheory/Routes.lean`, note `claude-codex-link/routes-to-a-participant.md`): when a participant is reached by one of several routes and the router is trained on the likelihood of the participant, the router enters only through the summed weight of the routes that end at each participant; routes with a common endpoint cannot be told apart and need not be, provided the decision sums them (the heaviest route can end at the wrong word). A page teaches the router only where routes disagree about the participant observed. Labels that mark an understood participant absent, kept with chance c, scale every named participant by c and inflate "absent": the order among named participants is the true one for every c, the comparison with "absent" is wrong by a known amount, and c cannot be read off the labels. So which participant is identified; whether there is one needs a source outside the labels.

**Registered for the workstation (E79, `references/learner_over_like_text_protocol.md`):** the learner of E74 to E78 over all training lines of MiniMind's file, scored frozen on held-out lines chosen by a hash of their text, after every doubling of the text and at two table sizes. Every figure at the baseline's scale so far is the learner still learning on one slice that the released network was trained on. E79 with E66b gives the learner and a network trained on the same lines the same test tokens, and with a count of arithmetic on both sides the ratio at equal quality.

## 8. The next steps this note commits to (revised 2 December 2026, morning)

1. Done (E64, section 7d): the fixed shares are replaced by units that learn, over many views.
2. Done (E65 to E70): the learner at the baseline's scale. The counted gains add but are small; the best counting learner reads the slice at 2.989 bits per character against 2.335 for MiniMind, and joined with it lowers its loss by 0.167.
3. Done (E72, E73, E75): generalisation over the passage, the open question of section 4, has its first registered device: a field of the signs' vectors at several time scales, read by learned units, its vectors learned while reading. On the second half of the first 2²⁶ tokens it is 0.347 bits per token below the plain learner, and unlike every counted view it kept most of its development gain at the larger scale. It is a small recurrent model trained by one step a token, beside counts that keep the facts.
4. **Done ([E74](field_at_scale_result.md)):** the learned field over all of MiniMind's text. The slice at 2.826 bits per character (E70: 2.989; MiniMind: 2.335), the last stretch 0.229 bits per token below E70, not fading over the text; joined with MiniMind 0.184 below the network (E70: 0.167). Four of five predictions held; the cost prediction failed (8.0 CPU-hours, 2.26 times E70's, twice predicted). Its cost is about 101,000 operations a token, learning included, against about 168 million to train a network of MiniMind's size (1,650 times fewer, at unequal quality: the learner is 0.49 bits per character worse). Asked to write, it produces clauses that read as Chinese for a phrase or two and no answer.
5. Next on this machine: reading the field differently after every sign for a vector a sign instead of a readout a kind (`field_sign_gain`, development: 5.206 against 5.142 for 121 kinds, in a sixtieth of the memory), and whether it adds to the kinds; clearing the field at passage ends (−0.018 in development); then E71, a small network beside the learner on this machine's CPU.
6. **The test that decides the main question,** on a graphics card: a network of MiniMind's shape trained beside the learner, its loss computed on the join, against the same network alone ([E61](training_beside_memory_protocol.md), E66). The learner now generalises over the passage too; a network asked only for what the learner cannot do should be smaller or sooner trained. Not yet shown. **E66 was run on Codex's RTX 4090 D on 2 December and does not answer it** ([result](training_beside_the_mixer_result.md)): its held-out text, the end of MiniMind's file, is English, and its training prefix is Chinese, so a learner that adapts as it reads was compared with networks that could not. Its four predictions held by the letter and the decision is withdrawn. Codex's control, the plain network given the same memory after training, came within 0.007 bits per character of the network trained beside it: on that evidence the cheaper course is to train the network alone and join the learner at evaluation. **E66b** ([protocol](training_beside_the_mixer_like_text_protocol.md), code in `scripts/gpu/`) repeats the test on like text, with held-out lines drawn by a hash, the learner scored frozen and that control at every evaluation. It is ready for the card.
7. What the image of a sign gives: as the field's starting vector, a character's printed picture is worse than its company and adds nothing beside it at equal width (development, section 7h). Its measured value stays where company is missing: unseen and rare characters (E4, E13), and a code by shape for a cheap learner (section 7d).
