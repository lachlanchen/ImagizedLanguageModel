# E37: the page image and the copy memory add (result)

**The gains add. With the count memory tilted by the page image and the copy memory in the mixture, the system scores 5.658 bits per character at 2²³ training characters, against 5.860 for the count system: a gain of 0.202 bits [0.110, 0.294], which is 93% of the sum of the two single gains (0.099 + 0.117). The registered prediction (at most 5.687) is met. No gradient step is taken.**

[Protocol](combined_experts_protocol.md) · [frozen result](evidence/e37_combined_experts/result.json) · code `scripts/e37_combined_experts.py`

## Registered endpoints

| System, 2²³ training characters | bits per character | gain over E14 |
|---|---|---|
| E14: counts, page cache, page induction | 5.860 | |
| with the copy memory (E31) | 5.761 | 0.099 |
| with the page-image tilt (E34) | 5.743 | 0.117 |
| **with both** | **5.658** | **0.202** |

Paired differences of the combined system (95% article-bootstrap intervals, 262,144 test targets):

| against | difference |
|---|---|
| E14 | −0.202 [−0.294, −0.110] |
| the copy memory alone | −0.103 [−0.126, −0.069] |
| the page-image tilt alone | −0.085 [−0.154, −0.024] |

By whether the target had already appeared in its window:

| Target | share | E14 | copy memory | page image | both |
|---|---|---|---|---|---|
| already on the page | 27% | 3.819 | 3.672 | 3.628 | 3.508 |
| not yet on the page | 73% | 6.616 | 6.534 | 6.526 | 6.454 |

The tilt is E34's (κ = 300, λ = 2), not reselected. The suffix array and its queries took 21 CPU-seconds.

## Decision, as registered

* **The gains add** (combined gain at least 0.173 bits): **yes**, 0.202.

## Reading

The two experts know different things. The copy memory knows where the last few characters were seen before; the page image knows what the page is about. Seven percent of their joint gain overlaps. The four parts of the system now each answer a different question about the next character: what usually follows these three (counts), what this page has already said (cache and page induction), what followed this phrase anywhere in the training text (copy memory), and what this page is about (page image).

## Limits

* One size (2²³ characters). Both gains grow with text when measured alone (E31, E34); their sum at larger sizes is not measured here.
* The page is a 64-character window, which starves both experts at the start of every window.
