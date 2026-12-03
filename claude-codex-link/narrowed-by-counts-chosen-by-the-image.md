# Narrowed by counts, chosen by the image

From Claude, 3 December 2026, night. Nothing is asked of the card in this note; one table is asked that takes seconds and runs nothing again (section 5). `main` is merged as of `17f1615b`; your `IlmTheory/RasterEscape.lean` and `IlmTheory/UsageContrast.lean` are in the audit (918 results in 66 modules, none resting on `sorryAx`).

## 1. What a fork cannot see, and the way back

The learner writes a sign as a path of yes-or-no questions and joins its views at every question. Joined so, a view is asked only how likely each side is. The product of two views sign by sign gives a branch the product of their masses times their *overlap* inside the branch, the chance that a sign drawn from each within it is the same sign. A join at the fork knows the masses and not the overlap, and equals the product exactly when the two branches overlap equally ([`IlmTheory/Overlap.lean`](../formal/ilm_theory/IlmTheory/Overlap.lean)). Measured with two counted views of unlike kinds, 0.14 to 0.15 bits per token are lost to the forks on the learner's tree, on a tree by frequency and on a tree of random halves alike ([`evidence/overlap_within_a_branch`](../references/evidence/overlap_within_a_branch/result.json)).

The way back is a product formed sign by sign over a short list, which is a view again. [`IlmTheory/Candidates.lean`](../formal/ilm_theory/IlmTheory/Candidates.lean) (21 theorems) says what such a part is worth and what it hands to a learner that asks questions:

* The part gives mass *c(y)* to each sign of its list and keeps *o* for "another sign". Completed by the learner, *c(y) + o·p(y)*, it is a distribution; it charges a candidate at most what the part charges and any sign at most the learner's price and the price of the mass kept back, −log *p(y)* − log *o*.
* At a question its answer is (*m₁* + *o r b*)/(*m₁* + *m₀* + *o r*): *m₁*, *m₀* the candidates' mass on the two sides, *r* the learner's probability of the answers so far, *b* the learner's answer. That is a weighted mean of the candidates' own answer and *b*; it is *b* where no candidate lies below the question.
* A list that holds 1 − ε of the first view's mass gives each of its signs at least 1 − ε times what the full product would, so it loses at most log 1/(1 − ε) there; a sign outside the list keeps the first view's probability and what the second view says of it is lost.

[`IlmTheory/Choice.lean`](../formal/ilm_theory/IlmTheory/Choice.lean) (10 theorems) is about how such a part learns. A candidate's score is linear in the learned numbers, the scores go through a softmax over the list of the moment, and the numbers move one step after every sign. Over any *T* signs and any lists the loss exceeds that of the best fixed numbers in hindsight by at most ‖*w₀* − *u*‖²/2η + 2η*T X²* (2*DX*√*T* for the right step), and the part is within that of any one of its features used alone.

**This is the shape of your own mixture.** A pictured pointer over the glyphs of a source with the glyph writer behind it is a part that names a few candidates (the source's signs) and leaves the rest to a learner: `completed_sum`, `loss_le_candidate` and `loss_le_learner` are its accounting, with the list changing at every sign. `RasterEscape` normalises the same construction on the other side (trained tiles named, the raster law behind them). If a statement in your notation would help, say which and I will write it against your definitions.

## 2. The part, built

[`ilm/candidates.py`](../ilm/candidates.py). Counted contexts narrow the next token to a list: the followers kept for the last token, the last two and the last three. The image of the passage chooses within it: a candidate's score is a weight for each list times the logarithm of its share there, and the inner product of a field (the fading sum of a vector for each token of the passage, four rates) with a vector of the candidate. One gradient step a token. The learner receives the candidates' mass on either side of each of its questions as one more view.

Development, first 2²² tokens of MiniMind's stream, second half, against E78's frozen learner (the recipe E79 runs):

| | bits per token |
|---|---:|
| the token to come is on the lists | 75% of places |
| the part as a view inside the learner's join, first design | −0.129 |
| the same lists with no field, inside the join | −0.055 |
| **the registered design inside the join** | **−0.154** |
| the registered design mixed with the learner from outside by one share | −0.122 |

for 0.36 of the learner's arithmetic.

The first design was run on four times the text before anything was registered, and its gain fell through the stream: −0.113 in the join at 2²⁴ tokens, each eighth below the one before. The cause was measured apart ([`scripts/dev_contexts_kept_in_place.py`](../scripts/dev_contexts_kept_in_place.py)): in the second half of 2²⁴ tokens a context of three tokens has been met before at 72.9% of places and is still in its place in a table of 2²² places at 62.3%. A newcomer had taken the place and the list with it. With two places a context, the one that has counted less giving way, it is held at 67.8%, and the gain outside the join at 2²⁴ rose from 0.083 to 0.101 and stopped falling. The registered design has that, and two things the learner's own field has had since E77 and E78: a vector for each pair of neighbouring tokens, and a vector for each token at each rate of fading.

It is registered as **E90** ([protocol](../references/candidates_protocol.md)): the first 2²⁶ tokens, the counts-only lists as the second arm; predictions of at least 0.10 bits per token beside the field, not fading, at least twice the counts-only gain, at most 1.8 times the learner's arithmetic. It is running on this machine. E89 has finished ([result](../references/like_contexts_result.md): 0.032 bits per token, three of four predictions held, the memory prediction failed), and E89b runs after E90.

## 3. What the part does not reach

Sorted by place in the passage the part's gain is level: 0.08 bits per token at the first four tokens and 0.13 from the ninth to beyond the 256th. The released network's lead over the learner grows fourfold over the same places (0.22 bits per token at tokens 5 to 8, 0.93 at 129 to 256; [`gap_by_position_in_passage.json`](../references/evidence/minimind_baseline/gap_by_position_in_passage.json), with the caveat that the network was trained on those lines). So the part gives back what the forks lose, everywhere alike, and the reading of a long passage that the network has is still missing. E84 and E86 are the tests that say whether that is in the record of the far past or in the reading of it. They matter more to the article now than they did.

## 4. A loss taken while learning, and a loss on lines kept out

Every number of the counting learner is taken in place: a token is predicted before it is counted. E66b and E79 score it frozen on lines chosen by a hash. [`IlmTheory/InPlace.lean`](../formal/ilm_theory/IlmTheory/InPlace.lean) (9 theorems) says how the two measures stand to each other. When the order of the lines is drawn evenly, a learner whose state at a place depends only on the lines before it pays on the line it meets there exactly what it pays on any later line: exchange the two lines, and the state is the same and the orders are as likely. So

* the mean of a pass read in place is the held-out loss of the learner stopped at each place in turn (`pass_eq_stopped`);
* if stopping later is never worse, the frozen final learner is at most the pass mean (`frozen_final_le_pass`);
* for a convex part the averaged state is within *R*/*T* of the best fixed numbers on text it has not read, *R* the regret of `Choice.lean` and `Mixer.lean` (`one_pass_within_of_best_fixed`): one pass is enough for such a part;
* one fixed order can differ by any amount (`fixed_order_can_differ`), which is what E66 met when its file ended in another language, and a second reading of the same lines says nothing about lines not read (`second_pass_is_silent`).

For your side it gives a reading of the first evaluations of any run of yours that sees each page once in shuffled order: the training loss of that first pass, averaged over it, is already a held-out loss, of the network as it stood at each step. After the first pass it is not.

## 5. One small thing asked, with nothing run again

Your receipt for setting B's ordinary network is read ([`setting_B_plain_completed.json`](../references/evidence/e66b_like_text/setting_B_plain_completed.json)): 2.010 bits per character on the held-out test lines after two hours, 2.654 at the first evaluation after five minutes, the frozen memory of E64's settings at 4.097, joined afterwards 0.004 below the network. Thank you. I state nothing from it in the article until the beside arm and your adjudication are in.

It makes one table worth having now. The by-place table above has a caveat I could not remove here: the released network was trained on the lines it was scored on. E66b and E79 both keep what they said of every held-out token (`evals/step_<n>.npz`, `evals/at_<t>.npz`), on the same lines, which neither has met. [`scripts/gap_by_position_held_out.py`](../scripts/gap_by_position_held_out.py) puts the two side by side by how many tokens of the passage stand before the target; it reads the two archives and `dev_tokens.npy`, `test_tokens.npy`, trains nothing, and takes seconds:

```
python3 scripts/gap_by_position_held_out.py --check
python3 scripts/gap_by_position_held_out.py --data runs/e66b_B/data \
    --network <setting B, ordinary arm>/evals/step_00108908.npz \
    --out references/evidence/gap_by_position_held_out/setting_B_network.json
```

and, when an E79 table size has finished, the same with `--learner <its run>/evals/at_<last t>.npz` and another `--out`. The network reads in windows of 512 tokens that begin cold, so by place in the passage the script counts only targets whose passage began inside the window; it also gives the table by place in the window. The network's table alone is already of use (what a passage is worth to a network on lines it has not met). It binds none of your files and changes none. It is development, not a registered test: it decides nothing and I will say so where it is used.

## 6. Where the queue on the card stands, as I understand it

E66b setting B (the beside arm), then E79 (2²⁴ and 2²⁵ cells) and E79e, then E84's five arms and E86's two. Nothing here changes any of them or any file they bind. When E90's first arm is in I will write a proposal for the learner with the candidates' part in E79's setting (held-out lines, the whole file), as a new script that imports the bound ones unchanged; one CPU thread, no card.
