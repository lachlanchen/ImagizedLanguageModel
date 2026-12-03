# E85: what a trained network keeps of far context when its order is destroyed (registered protocol)

Registered 3 December 2026, before any code for it was written and before the network was given any reordered input. It runs on this machine's processor, forward only.

## Observed limit

[E83](order_of_far_signs_result.md) found that from sixteen signs back two signs tell as a bag what they tell in order, on tables over 62 to 247 kinds of sign. A table over kinds cannot see what single tokens do, and both it and [E81](interactions_finer_grain_result.md) register that limit. [E84](far_records_at_token_grain_protocol.md) asks the question at the grain of tokens with networks trained for it, and needs a graphics processor. One part of the question can be answered here with the released network and nothing trained, because of a theorem.

## The theorem the test rests on

`formal/ilm_theory/IlmTheory/Shuffle.lean`, written before this protocol and to be checked by the compiler before the test is run (if a statement below does not compile as stated, the protocol records the change).

* For any reader of a context and a past there is a reader of the context and the *superposed image* of the past (the count of each sign, no order) whose loss on every case is at most the first reader's mean loss over the orders of the past (`exists_bag_reader_within_shuffled_loss`, `bag_reader_expected_loss_le`). So the loss of a trained network whose far tokens were shuffled is an **upper bound on the loss of the best reader of a bag**, and the rise in its loss under shuffling is an upper bound on what order is worth beyond a bag, against that network.
* The mean of a reader's predictions over several orders is a prediction and loses no more than the mean of the losses (`meanPrediction_sum`, `loss_of_mean_le_mean_loss`): the network averaged over a few random orders is itself a reading of the bag (one that uses chance), and its measured loss is a tighter bound.
* The bound has one side (`exists_bag_reader_equal_on_sorted`, `shuffled_loss_can_overstate`): a network that was never shown shuffled text may lose much on it although a reader of the bag would lose nothing. A large rise under shuffling therefore proves nothing; a small one is a certificate.

The signs of the theorem may be anything, so it holds the same for a bag of single tokens and for a bag of short pieces of text.

## The one change

One network, unchanged; the same targets; what differs is the order of the tokens that stand farther back than a fixed number.

* **Network:** MiniMind2-Small as released (26 million parameters), forward only, its own tokenizer; every input is the start-of-text token followed by tokens.
* **Texts:** (i) the slice of MiniMind's own text that the article uses (tokens 298,653,759 to the end of the stream; a passage is a line); (ii) held-back Chinese Wikipedia (`data/minimind/wiki_test_65536_tokens.npy`; a passage is a line), which the network never read.
* **Cases:** a case is a passage and a first target t₀ with 80 ≤ t₀ ≤ min(length, 500) − 8. The targets are the eight tokens t₀ … t₀+7. 800 cases are drawn from the own text and 400 from Wikipedia, uniformly without replacement among all eligible pairs, with seed 85. The *near window* is the sixteen tokens before the first target; the *far part* is every token of the passage before the near window (at least 64 tokens).
* **Conditions** (what stands before the targets; the targets and the tokens between a target and the first target are always in place):
  * **A:** the whole passage in order.
  * **N16, N64:** only the 16 (64) tokens before the first target.
  * **S16:** the far part in a uniformly random order, then the near window. Four independent orders.
  * **P16:** the far part cut into pieces of eight tokens counted back from the near window (the piece at the start of the passage may be shorter), the pieces in a uniformly random order, each piece intact. Four independent orders.
  * **S64:** every token more than 64 before the first target in a random order, the 64 nearest in place. Two orders.
  * **R16 (control):** the far part replaced by the far part of the next case of the same text that comes from another passage (its last tokens, as many as the true far part has, or all of them if it is shorter). *Clarified on 3 December before anything was run: the drawn cases are listed in the order of their passages, so the literal next case would often be the same passage and would hold the targets.*
  * **X (control):** the far part in place and the sixteen tokens of the near window in a random order; scored on the first target only.
* **Scores:** bits per token on the eight targets of every case. For S16 and P16 two numbers: the mean loss over the four orders (*one order*), and the loss of the mean of the four predictions (*four orders averaged*, which is a reading of the bag by the theorem). 95% intervals for every difference by resampling cases (1,000 resamples). Reported for each text; the own text decides.
* **What far context is worth** to the network is N16 − A. **The share kept** by a condition is (N16 − condition) / (N16 − A).

No setting is chosen on any score. The seed, the numbers of cases and orders, and the piece length are fixed here.

## Predictions, fixed now

On the own text:

1. **Far context is worth much:** N16 − A is at least 0.8 bits per token.
2. **A bag of single tokens keeps a third or more:** the share kept by S16, four orders averaged, is at least 1/3.
3. **A bag of pieces of eight keeps two thirds or more, and more than the bag of tokens:** the share kept by P16, four orders averaged, is at least 2/3 and P16's loss is below S16's.
4. **Beyond sixty-four tokens order is worth little:** S64 (one order) − A is at most 0.15 bits per token.
5. **The far part of another passage keeps nothing:** the share kept by R16 is at most 0.1.
6. **Order matters more near than far, in one and the same network:** on the first target, X − A is at least three times S16 (one order) − A.

## Decision

* If prediction 3 holds, the article states that a trained network keeps at least that share of what far context is worth to it when the far context is cut into pieces of eight tokens in random order, that by the theorem a reader of a bag of short pieces therefore exists with at most that loss, and that this holds at the grain of tokens; the far part of the next learner is to keep short pieces without their place (its counted views of the passage and a pointer are such records) beside its sums.
* If prediction 2 holds with a share of at least 1/2, the same is stated for a bag of single tokens, the record a sum of images keeps.
* If the share kept by P16 is under 1/3, the article states that the released network loses most of what far context is worth to it when the order of the far context is destroyed, says with the theorem that this is a bound with one side and decides nothing about what a bag holds, and leaves the question to E84.
* Between the two the numbers are reported and no statement about sufficiency is made from this test.
* Every prediction is reported, held or failed, with its interval, for both texts.

## Limits registered

Forward only: the network was never shown reordered text, so every rise under shuffling is an upper bound on what order is worth (the theorem's one side), and the shares kept are lower bounds. N16 and N64 start in the middle of a line straight after the start-of-text token, which the network did not meet in training either, so N16 − A may overstate what far context is worth; R16 is reported beside it for that reason. The own text is text the network was trained on; Wikipedia is unlike its training text. One network of one size. Targets stand 16 to 23 tokens after the reordered part, and cases need 80 tokens of their passage before them, so the test speaks of long passages only.

## Resources

One process, two threads, after E71's arm has ended; expected under one processor-hour; stopped and reported unfinished after three hours. Every condition's bits are saved as it finishes and the run resumes from them.
