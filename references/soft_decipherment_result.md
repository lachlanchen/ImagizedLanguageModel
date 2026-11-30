# E27: decipherment by expectation–maximization with a shape prior (result)

**It works. Treating the old page as a substitution cipher, with each sign's identity a distribution re-estimated by EM and shape as the prior, reads 43.7 % of the seal page and 48.4 % of the clerical page. Reading each position by itself gave 22.1 % and 20.0 %. The reader now gets nearly all that its candidate lists allow (49.1 % and 52.8 %). The page is still 2.4 bits per character worse than its modern form, so the 1-bit bar fails a third time.**

[Protocol, registered after E24's collapse and before any code](soft_decipherment_protocol.md) · evidence: [`result.json`](evidence/e27_soft_decipherment/result.json) · code: [`scripts/e27_soft_decipherment.py`](../scripts/e27_soft_decipherment.py)

| | Seal page | Clerical page |
|---|---:|---:|
| Shape alone (E17) | 3.2 % | 4.4 % |
| Shape and context, each position by itself (E19) | 22.1 % | 20.0 % |
| Hard pooling of a sign's occurrences (E24) | 2.2 % | 2.5 % |
| **Decipherment by EM (E27)** | **43.7 %** | **48.4 %** |
| Ceiling: true character among the sign's 128 candidates | 49.1 % | 52.8 % |
| E27 − E19 | +21.6 pts [+20.7, +22.3] | +28.5 pts [+27.3, +29.9] |
| Bits per character above the modern page | +2.40 [2.10, 2.68] | +1.99 [1.72, 2.21] |

Accuracy by EM iteration, seal: 28.0, 39.3, 41.6, 42.2, 43.1, 43.4, 43.6, 43.5 %.

**Registered decisions: soft pooling helps (yes, on both pages); a modern memory reads a seal page within 1 bit (no).**

## Reading

* **What changed.** E24 pooled a sign's contexts by hard votes and collapsed. Here the same pooling is soft: a sign's occurrences share one emission row, expected counts replace decisions, and each character's emissions must sum to one, so signs compete for characters. Nothing was trained by gradient; the transitions are the frozen count memory's.
* **Where the limit is now.** The reader is right for 89 % (seal) and 92 % (clerical) of the tokens whose true character is among its candidates. Half of the tokens have no chance because the recogniser did not list the character. A wider or better candidate list is the next gain, not a better decoder.
* **One sign, one reading.** Giving each sign the candidate with the largest total posterior beats reading each token by its own posterior (43.7 % against 36.6 % on seal).
* **Scope, as registered.** The page shows one historical image per character, so grouping a sign's occurrences is exact. A real inscription needs its signs grouped by shape first.
