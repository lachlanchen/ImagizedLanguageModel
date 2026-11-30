# E26: classes of similar meaning in a learner that only counts (result)

**The classes pay, and the gain is too small to be worth having: 0.006 bits per character at full data. It is larger with less text (0.027 bits at 2¹⁸ characters) and shrinks steadily, so the classes shift the learning curve by a constant and leave its exponent where it was.**

[Protocol, registered before any code](meaning_image_protocol.md) · evidence: [`result.json`](evidence/e26_meaning_classes/result.json) · code: [`scripts/e26_meaning_classes.py`](../scripts/e26_meaning_classes.py), [`ilm/meaning_image.py`](../ilm/meaning_image.py)

## At 2²³ training characters

| Test bits per character | All | Seen < 10 times | 10–99 | 100–999 | ≥ 1,000 |
|---|---:|---:|---:|---:|---:|
| E14 count system | 5.8601 | 13.567 | 11.357 | 9.183 | 5.368 |
| + meaning classes (512 clusters of 4,742 characters) | 5.8542 | 13.516 | 11.322 | 9.168 | 5.364 |
| + the same classes shuffled | 5.8600 | 13.567 | 11.356 | 9.182 | 5.368 |

* Meaning classes − E14: −0.0059 [−0.0098, −0.0032]. Against the shuffled classes: −0.0058 [−0.0095, −0.0032].
* **Registered decision: they pay** (both upper bounds below 0). **Worth having: no** (the registered size was 0.02 bits).
* For comparison, radical classes gave −0.0030 ([E23](shape_classes_result.md)), and a third of that survived shuffling. Classes from meaning give twice as much and none of it survives shuffling.

## Learning curve

| Training characters | 2¹⁸ | 2¹⁹ | 2²⁰ | 2²¹ | 2²² | 2²³ |
|---|---:|---:|---:|---:|---:|---:|
| Gain from meaning classes (bits) | −0.027 | −0.024 | −0.020 | −0.013 | −0.010 | −0.006 |
| Gain from shuffled classes | −0.001 | −0.001 | −0.000 | −0.001 | −0.000 | −0.000 |

Fitted exponents: 0.232 for E14 and 0.235 with meaning classes, on these six points. The difference is inside the fit's error.

## Reading

* Meaning learned by counting is real information for prediction: the shuffled control gives nothing, at every size.
* Used this way it helps most where evidence is thin and matters less as text accumulates. That is a constant shift. By `multiplier_grows` it cannot become a growing advantage.
* The class sat on the predicted side: the model predicted the next character's class and then the character. The registered next test, [E28](soft_context_protocol.md), puts meaning on the context side, where an unseen context can borrow from seen contexts that are alike.
