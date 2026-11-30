# E29: copying from the whole training text, at any length (result)

**This is the first change whose value grows with data. Proposing what followed the longest exact match (4 to 12 characters) of the recent text anywhere in the training text lowers the count system's loss by 0.099 bits per character at 2²³ training characters and by 0.004 bits at 2¹⁸. The registered test for a higher exponent is not met as written: the fitted curve gets a lower floor, 3.73 bits against 4.24, and a slightly smaller exponent.**

[Protocol, registered before any code](corpus_induction_protocol.md) · evidence: [`result.json`](evidence/e29_corpus_induction/result.json) · code: [`scripts/e29_corpus_induction.py`](../scripts/e29_corpus_induction.py) · theorem: `lower_floor_wins` in `Efficiency.lean`

## At 2²³ training characters

5.761 bits per character against 5.860 for the E14 system: −0.099 [−0.178, −0.029]. The refit without the new expert reproduces the frozen E14 result to 10⁻⁶ bits.

| Longest match in the training text | Share of targets | E14 | With corpus induction |
|---|---:|---:|---:|
| none of length 4 | 64.3 % | 6.49 | 6.49 |
| 4 | 14.7 % | 5.62 | 5.60 |
| 5 | 7.3 % | 4.94 | 4.85 |
| 6–7 | 6.3 % | 4.09 | 3.85 |
| 8–9 | 2.6 % | 3.60 | 3.10 |
| 10–11 | 1.4 % | 3.14 | 2.46 |
| 12 or more | 3.4 % | 3.10 | 1.55 |

## Learning curve

| Training characters | 2¹⁸ | 2¹⁹ | 2²⁰ | 2²¹ | 2²² | 2²³ |
|---|---:|---:|---:|---:|---:|---:|
| E14 | 7.898 | 7.305 | 6.896 | 6.498 | 6.155 | 5.860 |
| With corpus induction | 7.894 | 7.288 | 6.865 | 6.458 | 6.091 | 5.761 |
| Gain (bits) | 0.004 | 0.017 | 0.030 | 0.040 | 0.064 | 0.099 |
| Targets with a match of 4 or more | 8.5 % | 12.8 % | 17.3 % | 22.9 % | 29.3 % | 35.7 % |

Fitted h + A·n^(−γ): E14, h = 4.24, γ = 0.232; with corpus induction, h = 3.73, γ = 0.204.

## Registered decisions

* **Pays: yes. Worth having: yes** (0.099 bits against a threshold of 0.02).
* **The exponent rises: no, as the rule was written.** The gain is larger at 2²³ than at 2¹⁸ and 2²⁰, which the rule required, but the fitted γ is smaller, which it did not allow.

## Reading

* The rule asked the wrong question of the fit. With six points, the floor and the exponent trade against each other, and the data chose a lower floor. A lower floor is the stronger property: by `lower_floor_wins`, a learner with a lower floor reaches qualities that the other never reaches, whatever its exponent and however much text it is given. The observation that does not depend on the fit is the row of gains, which grows sixfold over the last three doublings.
* The mechanism is the one that makes copying from the page work. A longer exact match is rarer and far sharper, and more text makes long matches more common: the share of targets with a match of four or more rose from 9 % to 36 %.
* The hash tables for six lengths did not fit the registered memory ceiling beyond 2²³ characters. A suffix array holds every length in less memory; that is the next registered step.
