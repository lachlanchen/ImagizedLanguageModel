# E7: a gate that sees what it mixes (PTLM v4), registered protocol

Registered 29 November 2026, before any code for this comparison was written and before any model was fitted.

## Observed failure

In v2 and v3, top-1 accuracy on targets absent from the history stays below the count rule: 8.94 % against 9.43 % ([result](ptlm_v3_efficiency_result.md)). The real backward signals of the trained v3 locate the cause ([evidence](evidence/dynamics/v3_backward.json)):

* on targets already in the history, the pointer gate's gradient pushes it open (mean −0.065);
* on new words, it pushes it shut (+0.068);
* the trained gate separates the two only weakly: γ = 0.106 against 0.074.

The gate is a function of the context state $h$ alone. It never sees the two distributions it mixes.

## Theory

* By `gate_deriv`, the slope of the gate loss is $-\mathbb E_p[(\pi-q_0)/b]$.
* By `gate_slope_zero`, the gate should open exactly when $\mathbb E_p[\pi/q_0]>1$.
* By `gate_curvature`, the loss in the gate is convex.

A gate that sees statistics of $\pi$ and $q_0$ at the current position can therefore represent the opening rule directly. A gate that sees only $h$ must infer it.

## One bounded change

The pointer gate's logit gains a zero-initialised linear term in three statistics of the components it mixes at that position:

* $\log q_0(H)$, the base mass on copyable runs;
* $\log \mathbb E_\pi[\pi/q_0]$, the self-estimated likelihood ratio of `gate_slope_zero`, with $q_0$ floored at 10⁻⁴;
* whether an exact induction match exists.

The induction gate keeps its v3 form, inside the mass the new pointer gate leaves. Everything else is v3, unchanged:
* the full count memory, data, split and held books;
* the 894-update schedule and seed;
* the aware and blind arms, and the evaluator.

The new arm is called **v4**.

## Endpoints

1. All v3 endpoints.
2. **Gate discrimination:** the AUC of the trained γ for separating present from absent targets, on the same 5,568 held targets used for the v3 gradient diagnostic, with v3's AUC computed the same way.
3. Paired v4 − v3 log-loss and exact top-1 (book bootstrap): overall, on absent targets and on present targets.

## Decision

* **Success:** absent-target exact top-1 is at least the count rule's (point estimates), and v3 criteria 1, 2, 3a and 4 still hold.
* **Abandon component-informed gating** if both the gate AUC and the absent-target exact top-1 fail to rise above v3's.

There is no checkpoint selection and no seed rerun unless every arm is rerun and reported.
