# E24: reading an old page with hard pooling of a sign's occurrences (result)

**It fails, badly. Re-deciding each sign from the summed evidence of its contexts took the seal page from 22.1 % read correctly to 2.2 %, and the clerical page from 20.0 % to 2.5 %.**

[Protocol, registered before any code](type_consistent_reading_protocol.md) · evidence: [`result.json`](evidence/e24_type_consistent_reading/result.json) · code: [`scripts/e24_type_consistent_reading.py`](../scripts/e24_type_consistent_reading.py)

| Page | E19 (each position alone) | Round 1 | Round 2 | Round 3 | Round 3 − E19 | Bits above the modern page |
|---|---:|---:|---:|---:|---|---:|
| Seal | 22.1 % | 3.0 % | 2.2 % | 2.2 % | −19.9 pts [−21.2, −18.9] | +4.40 |
| Clerical | 20.0 % | 3.5 % | 2.5 % | 2.5 % | −17.4 pts [−18.6, −16.3] | +4.05 |

**Registered decisions: pooling a sign's occurrences does not help; the modern memory does not read the seal page.**

## Why

* A sign occurs 51 times on the seal page on average, and the frequent ones thousands of times. The context term is summed over all of them; the shape term counts once. With four fifths of the earlier text wrong, that sum is large and points at whatever is most common, and shape can no longer be heard.
* Nothing stopped two signs from taking the same character, so many signs took the same few frequent ones. A substitution cipher is one-to-one, and the model did not say so.
* Hard decisions make it worse each round: the reading the contexts are computed from degrades, and by round 2 the reader has settled at a poor fixed point (`reading_falls`).

The fix registered next, [E27](soft_decipherment_protocol.md), keeps every sign's identity as a distribution, re-estimates it by expectation–maximization, and accounts for each character's emissions so that signs compete for characters.
