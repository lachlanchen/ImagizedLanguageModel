# E88: is the word the unit of a network's far past? (registered protocol)

Registered 3 December 2026, before its code was written and before the network was given any of the inputs below. Forward only, on this machine's processor. It follows [E87](grain_of_order_result.md) and uses the network, cases, targets and frozen bits of [E85](shuffled_far_context_result.md).

## Observed limit

E87 found that the released network keeps 0.48, 0.68, 0.81 of what far context is worth to it when the far part is cut into runs of two, four, eight tokens that stay whole in random order, and 0.27 when single tokens are shuffled. The runs were cut at fixed places, which cut words. So the result does not say what the unit is. Two accounts fit it:

* **neighbours of any kind**: the network needs a far token together with whatever stood next to it, and a longer run keeps more neighbours;
* **words**: the network needs the words of the far part, and a longer run keeps more of them whole. The network's tokens are pieces of one to a few characters and a Chinese word is mostly two or more characters, so a cut at a fixed place often falls inside a word.

They differ in what the far record of a learner should hold: images of runs of a fixed length, or images of words (which the count system can find without being given gaps, [E58](../references/layer_above_the_character_result.md)).

## The one change

The far part (everything farther back than the sixteen tokens before the first target) is cut into units that stay whole and are put in random order, with the cuts placed in four ways:

* **W, at the boundaries of words.** The text of the far part is segmented by a standard segmenter (jieba 0.42.1, its default dictionary and default mode, nothing tuned). A cut is made at every boundary between tokens that is also a boundary between words; a token that spans several words stays whole.
* **WR, at other places with the same lengths.** The lengths of W's units, in tokens, are put in random order and laid along the far part, so there are as many units of each length as in W and their cuts fall where chance puts them.
* **C, at the ends of clauses.** A cut after every token whose text ends in one of `，。！？；：、,.!?;:` or a line break, and before and after a token that marks the start or end of a record.
* **CR, at other places with the same lengths**, as WR is to W.

Four random orders of the units for each, the lengths of WR and CR drawn afresh for each order; E85's 800 cases of the network's own text and 400 of held-back Chinese Wikipedia; the same eight targets. A, N16, R16 and the single tokens in random order are read from E85's frozen arrays, and the fixed runs from E87's. Before anything new is scored the script reproduces condition A on forty cases of each text to within 0.001 bits a token.

**Score**, as in E85 and E87: the share kept, (N16 − condition) / (N16 − A), the four orders averaged in probability, 95% interval by resampling cases. For W against WR and C against CR also the paired difference in bits per token with its interval. The own text decides.

## What a share certifies

Each rearrangement is the mean over a group of rearrangements of the past (the orders of a fixed set of units); by `IlmTheory.Orbit` the loss under it is an upper bound on the loss of the best reader of the *bag of those units*. So W's share is a lower bound on what a bag of words holds, and WR's on what a bag of runs of the same lengths holds, for this network. The bounds have one side.

## Predictions, fixed now

On the network's own text, four orders averaged.

1. **Cuts at word boundaries keep more:** W − WR is at least 0.10 of what far context is worth, and the 95% interval of the paired difference in bits excludes zero.
2. **A bag of words holds at least half:** W ≥ 0.50.
3. **Random cuts behave as fixed cuts:** WR is within 0.08 of the value read from E87's curve of whole runs at the mean length of W's units (interpolating linearly in the logarithm of the length, between single tokens at length one and E87's lengths).
4. **Clauses are nearly the passage:** C ≥ 0.85, and C − CR ≥ 0.03.
5. **The same on text the network never read:** measured from the control (R16), W − WR ≥ 0.10 on Wikipedia.

## Decision

* If prediction 1 holds, the article states that the runs that matter are words, with the two numbers, and the far record of the next learner is to hold images of words found by counting rather than of runs of a fixed length.
* If W − WR is below 0.05 and its interval includes zero, the word is not the unit: what the network needs of a far token is its neighbours of any kind. The article says so, keeps "short runs", and the far record holds runs of a fixed length (E87's four).
* Between the two, the numbers are reported without a statement about the unit.
* If prediction 3 fails, random cuts are not a fair stand-in for fixed cuts and the comparison is reported with that caveat.
* Every prediction is reported, held or failed. Nothing in E85's or E87's frozen results changes.

## Limits registered

One released network, forward only, never shown rearranged text: shares are lower bounds. One segmenter, made for modern Chinese prose; its words are one convention among several, and where a token spans words the unit is larger than a word. The mean length of W's units is not known until the code is written; it is reported, and prediction 3 is stated relative to it. The own text is text the network was trained on. The targets were scored before; no setting is fitted to them.

## Resources

Sixteen passes over 1,200 cases, about half an hour on two threads; stopped and reported unfinished after two hours. Script `scripts/e88_words_as_the_unit.py` (`run`, then no argument to assemble); it imports E85's and E87's scripts and changes neither.
