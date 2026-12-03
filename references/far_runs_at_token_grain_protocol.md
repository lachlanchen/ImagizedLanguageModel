# E86: a sum of images of short runs as the record of far context (registered protocol)

Registered 3 December 2026, before its code was written. It needs a graphics processor and is handed to the workstation with [E84](far_records_at_token_grain_protocol.md), whose setting, data, sampler, steps and scoring it shares. It adds two arms to E84's five and changes nothing in them.

## Observed limit

[E85](shuffled_far_context_result.md) found that a released network keeps 0.81 of what far context is worth to it when everything farther back than sixteen tokens is cut into pieces of eight tokens in random order, and 0.27 when it is shuffled token by token. By the theorem the test rests on (`IlmTheory.Shuffle`), a reader of a *bag of pieces of eight* exists that holds four fifths of that worth. The theorem says that such a reader exists. It does not build one that does a fixed amount of work for each token read: the reader it exhibits is the network itself run on the reordered text. E84 asks whether sums over single tokens are a sufficient record when a network is trained to read them. E85's decision asks the same of sums over short runs, and that arm is not in E84.

## The one change

Two further arms of E84's network (the same shape, the same starting weights of the shared parts, the same 1,024 targets a step in the same order, 20,000 steps, the same schedule and evaluation), which differ from E84's arm N only in what they are given of the passage farther back than the sixteen tokens before the target:

* **P (a bag of runs).** The passage is cut into runs of eight tokens counted from its start, so that a run is the same run whatever target is being predicted and its image is computed once. Every run that begins before the near window gives one image: the eight token images of the run (a table of its own for the far part, as in E84's arms B and F), concatenated in order, through a linear map to twice the width, a GELU, and a linear map back to the width. A run that the near window cuts gives the image of its tokens that stand before the window, the missing places filled with one learned image. The images of the runs are summed, each with the same weight, the sum scaled to unit weight as in arm B, and added to the first of the six slots. The sum does not know the order of the runs.
* **PF (fading sums of runs).** The same images in four sums that fade with the distance from the run's last far token to the near window (half-lives 8, 32, 128 tokens, and none; E84's weights, taken at that token), added to the first four slots.

Both records cost a fixed amount of work for each token read: a token enters one run, and a run's image is one small computation.

**Scores**, as in E84: bits per token, frozen, on every eligible place of the development and test tokens; shares of (N − A) with E84's arms N and A, which are not retrained; intervals by resampling passages (1,000 resamples); the test tokens decide.

## Predictions, fixed now

Shares are of (N − A) on the test tokens, at 20,000 steps.

1. **A bag of runs beats a bag of tokens:** P recovers at least 0.15 more than E84's arm B.
2. **A bag of runs holds half:** P recovers at least 0.5.
3. **Fading sums of runs beat fading sums of tokens:** PF recovers at least 0.10 more than E84's arm F.
4. **Fading sums of runs hold most:** PF recovers at least 0.7, and at least 0.6 for targets 128 or more tokens into their passage.

## Decision

* If prediction 4 holds, the article states that sums of images of short runs, a record with fixed work for each token, carry that share of what attention is worth to a network of this size at the grain of tokens, and that the unit that adds far back is the short run; the next learner's field is given images of runs longer than a pair.
* If PF recovers less than 0.05 more than F, runs add nothing to single tokens when a network is trained to read the sums, and the article says that what E85 certifies for pieces is this released network's need of local order to read at all, not information that a sum of single tokens lacks.
* Between the two the shares are reported and the learner's field is extended only if a development arm on this machine also gains.
* Every prediction is reported, held or failed, with its interval. E84's own predictions and decisions are not changed by this test.

## Limits registered

One size of network, one seed, one text, runs of one length cut at fixed places. The run's image is one small network of one form; a better one might hold more. As in E84, a record is read here by a trained transformer over six slots and sixteen tokens, not by the counting learner; what the learner's own reading makes of such a record is a separate question.

## Resources

Two arms of about half an hour each on the workstation's card, after E84's arms; an arm is stopped and reported unfinished after three hours. The script (`scripts/gpu/far_runs.py`) uses `scripts/gpu/far_records.py` as it stands and does not change it.
