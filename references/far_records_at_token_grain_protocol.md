# E84: are sums and pointers a sufficient record of far context at the grain of tokens? (registered protocol)

Registered 3 December 2026, before any code for it was written. It needs a graphics processor and is written for the workstation; nothing of it has been run at any size.

## Observed limit

The article's statement about far context rests on tables over kinds of sign. [E81](interactions_finer_grain_result.md) and [E83](order_of_far_signs_result.md) find that from sixteen signs back two signs tell as a bag what they tell in order, and that what a linear reading of their sum misses is small. Both were measured at 62 to 247 kinds and for two or three signs, and both documents register that limit: a table over kinds cannot see what single tokens far apart do together. Meanwhile a trained network gains more than a bit per token from what stands beyond sixteen tokens (Fig. 5c of the article: MiniMind given the last 16 tokens against the whole passage), and the counting learner, whose far part is a set of fading sums and counted views of the passage, recovers only part of that. Two explanations are open and they call for different work. Either the learner's *records* of the far context are insufficient at the grain of tokens (then the far part needs something that addresses single far tokens in order, as attention does), or the records are sufficient and the learner *reads* them less well than a trained network would (then the work is in the reading and its learning rule).

The two can be separated without the counting learner: give one and the same trained network the records in place of the far tokens.

## The one change

Five networks of one shape, trained on the same targets in the same order, that differ only in what they are given of the context farther back than sixteen tokens.

* **Text and split:** E66b's setting B on the workstation (`scripts/gpu/prepare_like_text.py --setting B`): 339,389,076 training tokens of MiniMind's file, every line ending in the tokenizer's line-end token; development and test tokens (65,536 each) from the held-out lines. A *passage* is a line. A position is *eligible* when 16 to 511 tokens of its own line stand before it.
* **Shape:** E66b's network (`LlamaForCausalLM`, width 512, 8 layers, 8 heads, 2 key-value heads, tied embeddings). Its input is six *slots* followed by tokens; it predicts the token after the last one.
* **Arms** (what the slots and the tokens hold; a slot not named holds a learned constant):
  * **N, near only:** the 16 tokens before the target.
  * **B, a bag:** the same, and slot 1 holds the sum of the images of all tokens of the passage that stand more than 16 back, divided by the square root of their number. The images are a table of their own (6,400 × 512), learned with the network. Nothing in the slot depends on the order of the far tokens.
  * **F, fading sums:** the same with four slots: sums of the far tokens' images weighted by 2^(−d/h), d the distance back from the nearest far token, for half-lives h of 8, 32 and 128 tokens and for no fading, each divided by the root of its summed squared weights. This is the record the counting learner's field keeps.
  * **FI, fading sums and two pointers:** F, and slots 5 and 6 hold the token that followed the last earlier occurrence in the passage of the token before the target, and the token that followed the last earlier occurrence of the two tokens before the target (a learned constant where there is none). This is the record of the learner's counted views of the passage.
  * **A, all tokens:** every token of the passage before the target, in order, with the network's ordinary attention.
  Each record of B, F and FI is kept with a fixed amount of work for each token read (an addition for each sum, a table of last occurrences for the pointers). The network may read the slots in any way its layers allow.
* **Training:** 20,000 steps; each step 64 passages (drawn by 64 eligible positions chosen uniformly) and 16 eligible targets in each (uniformly, with replacement), the same in every arm (the sampler is seeded by the step); AdamW, step 5·10⁻⁴ with 500 steps of warm-up and a cosine fall to a tenth, weight decay 0.01, gradient norm clipped at 1; one seed. The loss is on the 1,024 targets only, in every arm.
* **Score:** frozen at 5,000, 10,000 and 20,000 steps, bits per token on every eligible position of the development and of the test tokens. Differences between arms with 95% intervals by resampling passages (1,000 resamples). Beside the whole: by how far into its passage a target stands (16 to 31, 32 to 63, 64 to 127, 128 to 511 tokens before it).
* **The share a record recovers** is (loss of N − loss of the arm) / (loss of N − loss of A) at 20,000 steps on the test tokens.

No hyperparameter is chosen on any score. The development tokens are reported beside the test tokens and decide nothing.

## Predictions, fixed now

1. **Far context is worth much to the network:** N − A is at least 0.4 bits per token.
2. **A bag recovers a third or more:** the share of B is at least 1/3.
3. **Fading sums recover half or more, and more than the bag:** the share of F is at least 0.5, and F's loss is below B's.
4. **Sums and pointers recover most:** the share of FI is at least 0.7.
5. **Not only near the start:** for targets with 128 or more tokens of their passage before them, the share of FI is at least 0.6.

## Decision

* If prediction 4 holds, the article states that records kept with a fixed amount of work per token (four fading sums of images and two pointers) carry at least that share of what attention over the whole passage is worth to a network of this size, at the grain of tokens; the far part of the next learner keeps these records, and what the counting learner lacks against a network is then named as the reading of the records and its learning, not the records.
* If the share of FI is under 0.5, the article states that sums and pointers are not a sufficient record of far context at the grain of tokens, keeps the statement of sufficiency for kinds of sign only, and the next far part is to address single far tokens.
* Between the two the shares are reported and neither statement is made.
* Every prediction is reported, held or failed, with the intervals. If training of an arm does not finish, the arms that finished are reported at the last common evaluation and the decision is not drawn.

## Limits registered

One text, one shape, one seed, one length of training: a longer training could move the shares, and the three evaluations are there to show whether they are still moving. "Near" is sixteen tokens because that is where the article's comparison places the crossing. The pointers reach only the last occurrence. Arms B, F and FI have 3.3 million parameters more than N and A (the table of far images). A is given the far tokens with the network's own position code; whether it uses their order is not separated here (an arm with the far tokens shuffled would cost six times the others and is left for a second test if the shares fall between the two decisions).

## Resources

One graphics processor; expected about half an hour an arm at this shape, five arms; an arm is stopped and reported unfinished after three hours. Checkpoints every 1,000 steps; an arm resumes from its checkpoint.
