# E45: the base rate is the reader's own average on the page (registered protocol)

Registered 30 November 2026, before any code for this test was written, while E43 and E44 were still running.

## Observed failure, and a disclosure

E42's pooling makes six of 47 faces worse. On one of them, Mochiy Pop One (90.9% → 86.7% after one round), the tokens lost were looked at: 1,363 of 1,551 are the full stop, the enumeration comma and the comma, each read rightly at first and then given to the full-width dot, a sign 1,600 times rarer.

The cause is in what was divided by what. The rule adds log p(c | context) − log P(c) over a form's occurrences, with P(c) the sign's frequency in the training text. The theorem behind the rule (`pooled_posterior`) needs P to be the marginal of the same distribution whose conditionals are used. The count memory is not that: at contexts it has not seen it backs off to how many different contexts a sign has followed, which for a mark used between foreign names is far above its frequency. Such a sign gets a ratio above one almost everywhere, and wins any form that occurs often enough.

**Disclosure.** The diagnosis used one of the 47 faces after E42 had scored it. The change below was derived from the theorem's condition and has no setting to choose.

## One change

The base rate of a sign is the reader's own average probability for it over the page: P̄(c) = the mean, over all positions shown in the form, of p(c | context) as computed in the same pass. The pooled evidence for a form's candidate c becomes

  shape(c) + log P̄(c) + Σ over the form's occurrences of [ log p(c | context) − log P̄(c) ].

A sign the reader finds probable everywhere on the page earns nothing from being probable at one more place. Everything else is E42 (three rounds). The check of E44 is reported as a second variant, with the same base rate.

## Test

The 47 faces of E40 and the eleven of E43, on the same pages. Neither group is blind. For each face: tokens read and bits above the canonical text at the first reading, after three rounds, and with the check.

## Predictions, fixed now

1. After three rounds, at most three of the 58 faces are read worse than at first by more than one point of tokens.
2. Mochiy Pop One, LXGW Marker Gothic and Huninn, which E42 made worse, are each read no worse than at first by more than one point.
3. The median of the 47 faces is 96.4% or more (E42's median).

## Decision

* **The base rate was the fault** if predictions 1 and 2 hold.

## Resources

CPU only, 2 threads, 5 GB. No training. Saved face by face.
