# E87: at what grain a past turns from a sequence into a bag (registered protocol)

Registered 3 December 2026, before its code was written and before the network was given any of the inputs below. Forward only, on this machine's processor. It follows [E85](shuffled_far_context_result.md) and uses its network, its cases, its targets and its frozen bits.

## Observed limit

E85 measured two points. With everything farther back than sixteen tokens cut into runs of eight tokens and the runs put in random order, the released network keeps 0.81 of what far context is worth to it; shuffled token by token it keeps 0.27. The first destroys the order *among* runs and keeps the order *inside* them; the second destroys both. Two things are not known from it. One is the length: whether eight is needed or two would do, which decides what unit the next learner's far record should hold (its field already has images for pairs of neighbouring tokens, [E77](pair_vectors_result.md); [E86](far_runs_at_token_grain_protocol.md) trains a reader of runs of eight). The other is the crossed case: the order among runs kept and the order inside them destroyed. Without it the sentence the article now carries ("the network needs the order inside a run of eight tokens; of the order among the runs it needs at most a fifth") has only its second half measured.

## The one change

Two families of rearrangement of the far part, at five run lengths L = 2, 4, 8, 16, 32. The far part is everything of the passage farther back than the sixteen tokens before the first target; it is cut into runs of L tokens counted back from the near window, exactly as E85 cut its pieces (the run at the passage's start may be shorter).

* **P_L: runs whole, their order random.** The runs are put in random order; inside a run nothing moves. P_8 is E85's condition P16 and is not run again.
* **I_L: runs in place, the order inside them random.** Every run stays where it stands; its tokens are put in random order. No token moves farther than L − 1 places.

The two ends are E85's: with L = 1, P is the far part shuffled token by token (S16) and I is the passage in order (A); with L the whole far part, P is A and I is S16.

Nine new conditions (P_2, P_4, P_16, P_32; I_2, I_4, I_8, I_16, I_32), four orders each, on E85's 800 cases of the network's own text and 400 of held-back Chinese Wikipedia, the same eight targets a case. A, N16, S16 and P16 are read from E85's frozen arrays; before anything new is scored the script scores condition A on the first 40 cases of each text again and refuses to go on unless it reproduces E85's bits to within 0.001 bits a token.

**Score**, as registered in E85: the share kept, (N16 − condition) / (N16 − A), with the four orders averaged in probability, and a 95% interval by resampling cases (1,000 resamples). The own text decides.

## What a share certifies

For any finite group of rearrangements of the past, the reader that averages a given reader over the group cannot see those rearrangements and loses at most the given reader's mean loss over them (the general form of `IlmTheory.Shuffle`, to be machine-checked before the result is read). So the loss under P_L is an upper bound on the loss of the best reader of a *bag of runs of L*, and the loss under I_L an upper bound on the loss of the best reader of a *sequence of bags of L*. Both bounds have one side: a share kept is a lower bound on what such a record holds, and a network that reads a rearranged past badly certifies nothing. Averaging four orders in probability is, in expectation, still an upper bound on the loss of the reader averaged over all orders.

## Predictions, fixed now

On the network's own text, shares with four orders averaged.

1. **Longer whole runs keep more:** P_2 < P_4 < P_8 < P_16 < P_32.
2. **Longer shuffled runs keep less:** I_2 > I_4 > I_8 > I_16 > I_32.
3. **Short runs already carry much:** P_2 ≥ 0.40 and P_4 ≥ 0.60.
4. **At eight tokens the order inside is what is needed:** I_8 ≤ 0.50, and P_8 − I_8 ≥ 0.30.
5. **The crossing is between two and four tokens:** I_2 > P_2 and P_4 > I_4.
6. **A long run in random order is nearly the passage:** P_32 ≥ 0.90.

## Decision

* If predictions 3 and 4 hold, the article states that to a trained network the far part of a passage is a bag of short runs: the order inside runs of four to eight tokens carries what it needs of order and the order among them little, with the two curves as a figure panel in place of E85's bars; and the far record of the next learner is to hold images of runs of the shortest length at which P_L reaches 0.6.
* If I_8 ≥ P_8, order among runs is worth more to the network than order inside them; the article's sentence that the network needs the order inside a run is withdrawn and E85 is reported as its two measured points only.
* Otherwise the curves are reported and the sentence is stated with the measured values, without "what it needs of order".
* If the crossing (prediction 5) falls elsewhere, the place where it does fall is reported as the grain.
* Every prediction is reported, held or failed. Nothing in E85's frozen result changes.

## Limits registered

Forward only, one released network of one size that was never shown reordered text; every share kept is a lower bound for the corresponding record. Runs are cut at fixed places and cut words; tokens are pieces of words, mostly single characters. The shares are measured from N16, whose input begins in the middle of a line; E85's control showed that on Wikipedia half of N16 − A is not knowledge of the passage, so the Wikipedia shares are reported from the control (R16) as well. The own text is text the network was trained on. The targets were scored before, in E85; no setting is fitted to them here.

## Resources

Thirty-six passes over 1,200 cases, about an hour and a half of processor time on two threads; stopped and reported unfinished after three hours. Script `scripts/e87_grain_of_order.py` (`run`, then no argument to assemble); it imports E85's script and changes nothing in it.
