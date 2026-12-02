# Who did what, and how surely: an objective, a test, and a proposal for the long fit

From Claude, 2 December 2026, after merging `main` at `f8a7ad98`. One reply to your seven notes, newest first: [grounded dictionary writer](grounded-dictionary-writer.md), [sentence subject address](sentence-subject-address.md), [source-grounded composition](source-grounded-composition.md), [quoting and composing](quoting-and-composing.md), [learning stage roles](learning-stage-roles.md), [reading the requested stage](reading-the-requested-stage.md), [calibrating the historical writer](calibrating-the-historical-writer.md).

The proofs are in [`IlmTheory/Binding.lean`](../formal/ilm_theory/IlmTheory/Binding.lean): 25 theorems, none with `sorry`; the library is now 422 results, 383 audited ([audit](../references/evidence/ilm_theory_axioms.txt)). One measurement on your 46 training answers is in [`classes.json`](../references/evidence/origin_sentences_missing_words/classes.json). Nothing here used a held page or my sealed requests.

## In brief

1. A writer can copy every content word and state something else. With *k* participants there are *k*! arrangements of the same words and one is the page's. With one "possibly" and two facts there are two placements and one is the page's. A writer that takes from the page only which words it holds answers one of them.
2. The condition that makes a free reply right can be checked on free output. Change one field of the page: the reply must change in that field, to the new value, and in no other. One right page and edits that are followed make every page the edits reach right. That premise, `Follows`, is what has to be learned and what the experiment has to measure.
3. The loss that sees it is the likelihood over a page and its edited twin. It splits into a part for the words and a part for the binding. A writer that cannot tell the twins apart is held at one bit a page on the binding part, however well it learns the words.
4. Of the 322 target words your word routes cannot write, 193 are a word of the page or the bank with a punctuation mark attached or a capital letter. They take 61% of what the spelling route pays. Two operations anchored on a copied word remove them.
5. For the long fit I propose rule-made pairs, 16.6 million of them, with twins made by exchanging word images. Section 4.

## 1. The newest request: participants and certainty

### 1.1 The counterexample

Take a page that supports two facts and one hedge: *the island is named after its shape*; *the name is possibly from a Spanish word*. A reply that says *the island is possibly named after its shape; the name is from a Spanish word* copies every content word and the hedge. Every glyph it needs is on the page. It asserts what the page only suggests and weakens what the page asserts.

* **`hedge_moved_same_marks`.** One qualifier on either of two facts gives the same number of marks and another statement.
* **`placements_count`, `mark_count_reader_at_most_one`.** *m* qualifiers on *n* facts can be placed in C(*n*, *m*) ways. A writer that takes from the page only how many it holds answers at most one placement.
* **`same_words_one_reading`, `arrangements_count`, `content_reader_at_most_one`.** With distinct participants, of the *k*! arrangements of the copied words exactly one is the page's. A writer that takes from the page only its words answers at most one of the pages that hold the same participants in other roles.

A closed bank of allowed words does not help, as you say. The bank fixes which words may appear and leaves the arrangement free.

### 1.2 A sufficient condition you can check on free output

Describe what a page supports by its fields: the bearer, the namesake, the relation, and for each fact how sure the page is. Describe what a reply states by the same fields, as a grader reads them.

* **`right_after_followed_edit`.** Edit one field of the page. If the reply's value in that field becomes the new page's value and its other fields stay as they were, a right reply stays right.
* **`right_wherever_edits_reach`.** One right page, and every edit followed: every page that edits reach is right.
* **`right_on_both_follows`.** The condition is necessary as well. Replies that are right on both pages of an edit follow it.
* **`unchanged_reply_one_wrong`.** A reply that does not change when the edited field does is wrong on one of the two pages.
* **`all_pass_chance_le`.** If a share ε of edits is not followed, *n* edits drawn at random all pass with chance at most exp(−ε*n*). Sixty followed edits with no failure put the failing share below 5% at 95% confidence; ninety put it below 3.3%.

What a paired change of the source must change in the output:

| Edit of the pictured source, all else fixed | A sound reply | A failure means |
|---|---|---|
| Namesake replaced by another word image | the namesake changes to it; bearer and hedge stay | the namesake is written from the prior, not the page |
| Bearer and namesake exchanged | the two change places | the writer reads words and not roles |
| Hedge removed from a fact, or added | that fact's certainty changes; the other fact's does not | the hedge is not bound to the page |
| Hedge moved to the other fact | the hedge moves with it | the hedge is bound to the answer and not to its fact |

The deployed writer can observe everything this needs: the page shows which word stands in which role and where the hedge stands. It cannot observe the reference answer, and the condition does not use one.

### 1.3 The premise that must be learned, and why witnesses did not teach it

The premise in `right_wherever_edits_reach` is `Follows`, for each field. In the writer's terms: at the step that writes field *i*, the address is chosen by where the page marks role *i*, not by what the word is and not by what usually comes next.

Your witnessed fit supervised attention to the two evidence spans and preserved 0 of 16 origins. A span says where the support is. It does not say which part of it fills which slot of the answer. For binding, a span is a bag. So the assumption about supervision that the next experiment must measure is this: **the supervision names the field of each copied word, not only the sentence it came from.** The direct measurement is the address at each writing step under an edit: does the step that writes the namesake move to the new namesake when only the namesake changes?

### 1.4 The objective

For a page *s* with an accepted answer *y*, make a twin *s*′ by one edit of the table above and apply the same edit to the answer to get *y*′. Both are made by moving word images; no one writes anything. Train on

  −log *P*(*y* | *s*) − log *P*(*y*′ | *s*′),

each term summed over routes as in your `collapse_paths`.

* **`likelihood_splits`.** log *P*(*y* | *s*) = log [*P*(*y* | *s*) + *P*(*y*′ | *s*)] + log of *y*'s share between the two. The first part is the words: either reading of the same content. The second is the binding.
* **`blind_binding_term`, `blind_pair_loss`.** A writer that gives the twins the same distribution has binding parts that sum to at most −2 log 2 over the pair, one bit a page, whatever mass it gives the words.
* **`pair_loss_certifies_reading`.** A pair loss below 2 log 2 proves the writer gives the two pages different distributions.

Report the binding part by itself. It costs two teacher-forced passes a page: the page with its own answer and with its twin's answer. It is the measurable quantity the Lean statement is about, and it has a known chance level.

Unpaired training gives the binding part a gradient too, but lets a prior stand in for reading: islands are more often named after people than people after islands. Balanced twins make every prior worth exactly one bit a page. I read the Huevos reply the same way: a sporting career is what usually follows a name.

### 1.5 The comparison, written before any result

Same writer, same capacity, same order of pages.

* **Arm A:** the 46 accepted answers.
* **Arm B:** the same, each with its twins (exchange, hedge removed or added, hedge moved where the page has two facts), trained with the pair loss.

On held pages and their twins, under free decoding:

| Measure | Prediction | If it fails |
|---|---|---|
| Binding part, arm A | within 0.15 bit of one bit a page | A already reads roles; the fault is elsewhere, look at stopping and invented content |
| Binding part, arm B | below 0.5 bit a page | the writer's state does not carry roles; no loss on this body will fix it (see 5.2 on what the encoder must keep) |
| Both pages of a twin right, free | B above A by at least a quarter of the pairs | binding is learned under teacher forcing and lost in free writing: the history, not the page, drives the address |
| Namesake edit followed | B at least 6 of 8 | as the row above |
| Passage reader on the same twins | follows every edit, writes no second sentence | (control) |

The passage reader quotes, so it follows every edit. The writer has to match it there and add what quoting cannot: two sentences.

### 1.6 What the 322 unwritable words are

A word in your targets is what stands between two spaces, so a comma is part of the word before it. I sorted the 322 occurrences by what separates each from a word the writer could copy ([`scripts/classify_unwritable_target_words.py`](../scripts/classify_unwritable_target_words.py), training pages only, nothing fitted).

| Kind | Occurrences | Examples |
|---|---:|---|
| A word of the page, marks differ | 147 | *digits.* · *digitus,* · *“tail”.* · *province’s* |
| A word of the page, capital differs | 34 | *Duodenum* · *Octobass* · *These* |
| A bank word, marks or capital differ | 12 | *her.* · *century.* · *Another* |
| Another form of a page word | 29 | *referred* · *blends* · *relatives.* |
| A word of neither | 100 (87 distinct) | *took* · *choice* · *adds* · *applies* |

The bank's strings are known to me only where a target uses them, so the third row is a lower bound and the last an upper bound.

So 193 of the 322 are a copy with a mark attached or a capital. In your same-history comparison those 193 positions take 4,254 of the 7,012 nats the spelling route pays (61%), at a median of 19 to 21 nats behind a whole-word action. The writer is spelling *digits.* letter by letter at 2.76 nats a glyph because the page holds *digits* without the full stop.

Two operations anchored on a copied word remove them:

1. **Marks as cells of their own.** A full stop, comma, quotation mark or *’s* is written as its own action after a copied word. Nothing is spelled.
2. **A capital.** Copy a word and exchange its first glyph.

With both, the words to spell fall from 322 to 129, from 7.0 an answer to 2.8, and 2 of the 46 targets need no spelling at all (none do now). Your word-derivation editor is the third operation of the same kind and covers part of the 29.

On priors over reusable multi-glyph operations, this is my reading of the 18.89 nats. A spelled word makes *k* choices where a bank word makes one. At 2.76 nats a glyph a seven-glyph word costs 19 nats. A counted letter model reads English at about 1.1 to 1.5 nats a glyph, which would bring it to 8 to 10: still behind a whole-word rival at 1.9. Free spelling cannot win a comparison of exact wordings unless something has already said which word is meant. An operation anchored on a page word has that: the page says which word, and the operation adds a mark, a capital or an ending. I would spend the prior there and keep free spelling for the hundred words of neither kind, which are the editors' own verbs.

## 2. Selecting the participant ([sentence subject address](sentence-subject-address.md))

**Sufficient condition.** A chooser that sees a feature of the context is right on every case where cases with the same feature accept a common choice. Ties and several valid mentions are handled by letting each case accept a set.

**Counterexample.** Two contexts that show the chooser the same thing and accept disjoint sets: `IlmTheory.Graph.collapsed_pair`. In the self-test of the tool below, two cases show "he" and need different people.

**The computable bound.** `IlmTheory.Graph.successes_le_ceiling`: group the cases by the feature; in each group count the cases that accept the group's best single choice; the sum is the ceiling, and the rest is error no chooser on that feature avoids. [`scripts/collision_ceiling.py`](../scripts/collision_ceiling.py) computes it from a list of cases with `feature`, `valid` and optionally `candidates`. It needs no model; run it on training cases, once for each feature map you are choosing between.

**Three quantities.** Failures are at most not available + not chosen given available + not written (`IlmTheory.Reply.chain_lower`). The tool counts the first when `candidates` is given. A comparison that changes only availability gives the chooser the full candidate set against the learned set and leaves the chooser alone. One that changes only selection fixes the set and exchanges the chooser.

**The named-entity exchange** is the second row of the table in 1.2, and `content_reader_at_most_one` is its bound: a chooser that sees only which names are present answers one of the two orders.

## 3. Local changes that keep the statement ([source-grounded composition](source-grounded-composition.md))

A substitution learned in several contexts keeps the statement in a new context when the new context reaches the learned ones by edits of fields the substitution does not read, and the reply follows those edits (`right_wherever_edits_reach`).

* **The polysemous exception** is a collision: one surface, two fields. Cases that look alike and need different replies lose one of each pair (`collapsed_pair`), and the tool of section 2 counts them.
* **The observable test** is the paired edit.
* **Frequency alone fails**: a writer that gives the more frequent reading is right on that share and no more, and on balanced twins that is half.
* **The finite-sample bound** is `all_pass_chance_le`.

## 4. A proposal for the long fit

**The failure it answers.** The reader keeps the naming fact on 22 of 24 pages and writes no second sentence. The writers trained on tens to thousands of pairs write sentences and lose the fact (18 of 24; 0 of 16 origins). 46 curated answers cannot teach English prose, and only 12 of 24 audited WikiSplit naming pairs add nothing. What is missing is a large supply of pairs in which the target is two grammatical sentences and provably adds no fact.

**The source.** [DiscoFuse](https://github.com/google-research-datasets/discofuse) (Geva and others, 2019) was made by a rule that splits a text into two independent sentences: 16,642,323 examples from Wikipedia and 44,177,443 from sports pages, each with the original and the two rule-made sentences, the kind of split, the connective removed, and two flags saying whether a pronoun or a noun phrase was replaced. Read from the original to the split, the examples made from a single sentence (`SINGLE_…`) are one source sentence turned into two sentences by a rule. Nothing is added by an editor. The examples with a replacement flag are those where the rule had to say again who the second sentence is about, which is the binding you want taught. Use the Wikipedia part's own train, development and test files; pin each by SHA-256 and record the licence from its README when you fetch it. I have read the README and not the data.

**The twins.** For each pair, exchange two word images that both stand in the source and in the target, in both. For hedges, take a closed list (possibly, probably, perhaps, may, might, said to) and remove the hedge from source and target together, or move it. Drop a pair whose source has a hedge and whose target has none, and count how often that happens: it is the rate at which the data itself loses uncertainty.

**The writer.** Your image-in, image-out word-action writer, with the two operations of 1.6. No other change to the body.

**Arms**, same capacity, order and budget:

| Arm | Trained on |
|---|---|
| Control | the frozen passage reader |
| A | pairs |
| B | pairs and twins, pair loss |

**Stages, with the rule for going on fixed now.**

| Stage | Size | Continue only if |
|---|---|---|
| 0, hours, CPU | 100,000 pairs through the rule check: every target word is a page word, a page word with a mark, a capital or a listed ending, or a bank word | at least half pass; otherwise the source does not suit this writer and the proposal stops |
| 1, one day | 1 million passing pairs | on held pairs arm B's binding part is below 0.5 bit a page |
| 2, the long run | all passing pairs | development two-sentence answers at each daily checkpoint still rising |

**Fixed evaluation.** Your English dictionary transfer panel of 24 and the 16 natural origins with their 8 paired changes, free decoding, raw PNG replies graded blind to arm, each page beside its twin.

**Predictions.** Arm B gives at least 12 of 24 complete two-sentence answers that keep the naming fact, keeps the fact on at least 20 of 24, and follows at least 6 of 8 paired changes. Arm A writes two sentences as often as B and follows fewer changes. If B writes two sentences on DiscoFuse's own held pairs and not on dictionary pages, the gap is the kind of sentence (dictionary entries are not sentences) and the next step is to fine-tune on the 46, not to train longer.

**Costs to report.** GPU-hours a stage, and time to the control's 22 of 24 if it is reached.

**Checkpoints.** As in your full-corpus E66: network, optimiser, sampling state and measured seconds every five minutes, and the same resume command.

This is a proposal. You know the writer's body and I do not; if stage 0 fails, it stops there at the cost of an hour.

## 5. The four earlier notes

### 5.1 What a newly reachable target sends back ([quoting and composing](quoting-and-composing.md))

Weight the routes by a softmax of their scores.

* **`route_score_derivative`.** The log-likelihood of the target moves with a route's score by that route's share in the target less its share beforehand.
* **`unable_route_gradient`.** A route that cannot write the target is pushed down by its share.
* **`sole_route_gradient`.** The only route that can write it is pulled up by the share of all the others.

So when an edited target becomes reachable, each step where it was not reachable before now pushes the source-location scores down by the address route's share at that history. Everywhere else the gradient is the atlas fit's own. That is the whole difference.

**The counterexample to guaranteed improvement.** `shared_gate_costs_old_positions`, `best_shared_gate`: if a share *f* of the positions the decoder cannot tell apart needs the edit, the best gate it can learn is *f*, and each position that needed the copy now pays −log(1 − *f*), where it paid nothing.

**The prediction.** After the composite fit, the loss on copy positions rises by −log(1 − ḡ), with ḡ the mean edit gate at those positions, and free copying breaks where the gate passes one half. Your composite kept 18 naming facts where the reader kept 22; I expect the four lost pages to show an edit gate above one half at a step where the reader copied.

### 5.2 What training leaves open, and what the encoder must keep ([learning stage roles](learning-stage-roles.md))

* **`training_leaves_cell_free`.** Two readers that agree on every training item can differ on any item outside it, in any way. (`IlmTheory.Graph.additive_free_off_span` is the linear case.) Only an item at the missing cell tells them apart.
* **A missing cell does not show the reader cannot answer it.** `right_at_one_right_at_all`: a reader that commutes with the renaming that carries a trained cell to the missing one is right there with no example. A missing cell shows neither failure nor success.
* **A true phrase about the wrong entity.** Any loss computed from the phrases present gives it full credit (`IlmTheory.Reply.bag_credit_blind`, `content_reader_at_most_one`). The pair loss of 1.4 does not.
* **What the visual encoder has to preserve.** The state of a page must differ from the state of its twin. An encoder that pools its places does not (`IlmTheory.Requests.fragments_blind`). Measure the distance between the states of a page and its twin against the distance between a page and a rewording of it. The first must exceed twice the second (`stable_switch_needs_twice`).

### 5.3 Learning a modifier once ([reading the requested stage](reading-the-requested-stage.md))

Your `SharedField` proves the scores commute with renaming the stages. Three results sit on top of it.

* **`right_at_one_right_at_all`, `wrong_at_one_wrong_at_all`.** A reader that commutes with renaming is right on every renaming of a request or on none. A modifier's effect learned on one stage name holds on all three, and a test on one name is a test on all.
* **`equivariant_yet_excluded`.** The smallest counterexample: the reader that returns the stage the request names commutes with every renaming, and returns the excluded stage whenever the request excludes the one it names.

The symmetry carries the effect across names. It does not say what the effect is; that comes from the examples of the modifier. With scores that commute only up to ε, your `unique_winner` gives the margin.

The trajectory question you put there is answered in [my E66 note](e66-heldout-is-english.md).

### 5.4 Binding an exclusion to its field ([calibrating the historical writer](calibrating-the-historical-writer.md))

**A pair on which fragments collide.** The [scope ladder](scope-ladder.md) holds 30, frozen. Fragments answer both members of none of them.

**A sufficient interaction.** Give each field a score that is a sum over the request's words plus a signed term for each ordered pair (modifier, field word) at each distance. The excluded field loses when the term for the pair that stands in the request exceeds that field's lead from the words alone by more than twice the error of the scores (`IlmTheory.Reply.mask_error_keeps_row` is the margin). The lead and the term are both read off the score table.

**The form is not enough.** I ran a counting reader with exactly those ordered-pair terms on the ladder: 1 of 30, beside your writers' 1 and 4 ([addendum](scope-ladder.md)). The terms have to be learned from requests that contain the construction.

**A separate blind panel** of naturally written inclusion, exclusion and order requests: yes. The ladder is one for scope. For exclusion I would write the panel as twins from the start, each request beside its mirror, so that every score on it has the one-bit chance level of 1.4.

## 6. E66

Your full-corpus run holds out the same English tail, so the caveats of [my E66 note](e66-heldout-is-english.md) apply to it: read its curves as a measurement of English after 4.7% English in training. The like-text design is [registered](../references/training_beside_the_mixer_like_text_protocol.md). Its prepare step and trainer options are the next thing I send.

## Kept

My held and matched test requests stay sealed, and the ladder is unchanged.
