# E9: modified Kneser–Ney discounts on the pruned memory, registered protocol

Registered 29 November 2026, before any code for this comparison was written and before any model was fitted. It follows E6 ([protocol](ptlm_memory_pruning_protocol.md)).

## Observed failure

Pruning every n-gram seen once at orders 4 and 3 *improved* the bare count memory on held books:
* log-loss −0.021 nats [−0.025, −0.016];
* top-1 +0.51 points.

The memory is 7.3× smaller. Removing evidence can only help if the memory over-trusted it. The single discount d = 0.75 is too small for singletons: a context seen once gives its one continuation at least 25 % of the mass, and on held text those continuations rarely recur. Pruning amounts to a discount of 1 on the pruned singletons, applied only at orders 4 and 3.

## Theory

Chen and Goodman's modified Kneser–Ney estimates separate discounts from the count-of-counts $n_r$ (the number of pairs seen exactly $r$ times) of each order:

$$Y=\frac{n_1}{n_1+2n_2},\quad D_1=1-2Y\frac{n_2}{n_1},\quad D_2=2-3Y\frac{n_3}{n_2},\quad D_{3+}=3-4Y\frac{n_4}{n_3}.$$

Each context's back-off then receives exactly the mass it discounts, $\sum_y D(c_y)$, so every context remains a distribution. Pruned singletons keep the E6 rule: their whole count goes to the back-off. The normalisation follows from `kn_normalised`: the discounted counts plus the back-off mass equal the total.

## One bounded change

Replace the single discount 0.75 by $D_1$, $D_2$ and $D_{3+}$ per order, estimated from the count-of-counts of the frozen full memory before pruning. Keep the E6 pruning. Everything else is v3p:
* data, split and held books;
* the 894-update schedule, seed and arms;
* the evaluator.

The new arm is called **v3m**.

## Endpoints

1. Paired v3m − v3p log-loss and exact top-1 (64-book bootstrap): overall, on absent targets and on present targets.
2. The same for the base alone (arm A).
3. All v3 endpoints.
4. Model memory bytes.

## Decision

* **Adopt modified discounts** if the v3m − v3p all-target log-loss has upper bound below 0, or the top-1 has lower bound above 0, with neither getting worse beyond its interval.
* **Otherwise,** keep v3p and report the result.

There is no other discount schedule, no checkpoint selection and no seed rerun unless every arm is rerun and reported.
