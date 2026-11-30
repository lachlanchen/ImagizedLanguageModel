# E15: a learned correction on the count system (result)

**By the registered rule the pixel correction adds to the count system, and the amount is negligible: 5.8587 bits per character against 5.8601, a difference of −0.0013 [−0.0020, −0.0005], for 6,639 CPU-seconds of training on top of the count system's 77. The table correction adds nothing (+0.0004 [−0.0035, +0.0059]). Inside the hybrid, pixels beat a table exactly where the theory said: by 2.4 bits on characters never seen in training and 1.2 bits on characters seen fewer than ten times, fading to a small loss on frequent ones.**

[Protocol](ilm_u_protocol.md) · frozen results [`KT.json`](evidence/e15_zh/KT.json), [`KG.json`](evidence/e15_zh/KG.json), [paired summary](evidence/e15_zh/summary.json) · code `scripts/train_zh_hybrid.py`

## Registered endpoints

Bits per character on the 262,144 test targets; the base is the frozen E14 system at 5.8601.

| Updates | KT (table tilt, 2.07 M parameters) | KG (pixel tilt, 0.87 M parameters) |
|---|---|---|
| 256 | 5.8732 | 5.8597 |
| 512 | 5.8679 | 5.8588 |
| 1,024 | 5.8605 | **5.8587** |
| Training CPU-seconds at 1,024 | 3,604 | 6,639 |

Paired differences at 1,024 updates (95% article-bootstrap intervals), by how often the target character occurred in training:

| Target's training count | share of targets | KT − E14 | KG − E14 | KG − KT |
|---|---|---|---|---|
| all | 100% | +0.0004 [−0.0035, +0.0059] | **−0.0013 [−0.0020, −0.0005]** | −0.0017 [−0.0067, +0.0020] |
| 0 (never seen) | 0.10% | +2.45 [2.38, 2.69] | +0.008 [0.006, 0.020] | **−2.44 [−2.68, −2.38]** |
| 1–9 | 0.22% | +1.22 [1.10, 1.35] | +0.017 [0.009, 0.025] | **−1.20 [−1.34, −1.08]** |
| 10–99 | 1.6% | +0.265 [0.240, 0.291] | +0.013 [0.010, 0.015] | −0.252 [−0.279, −0.227] |
| 100–999 | 9.7% | +0.054 [0.049, 0.058] | +0.013 [0.012, 0.014] | −0.042 [−0.046, −0.037] |
| ≥ 1,000 | 88.4% | −0.016 [−0.018, −0.015] | −0.003 [−0.004, −0.002] | +0.013 [0.012, 0.015] |

Cost: E14 takes 77 CPU-seconds. With training, KT takes 3,681 and KG 6,716.

## Decisions, as registered

* **The pixel correction adds to the count system** (KG − E14 has an upper bound below 0): **yes**, by 0.0013 bits.
* **Pixels against a table inside the hybrid** (no threshold): overall the two do not differ (−0.0017 [−0.0067, +0.0020]). By bin the theory's prediction (`shape_information_bound`) holds: pixels win on unseen and rare characters and the difference fades, then reverses slightly, on frequent ones.
* **Abandon the neural correction at this scale** (neither arm below E14): **no** by the rule, because KG is. In practice the gain is one thousandth of a bit for 87 times the computation.

## Reading

* A table correction spoils what it has no data for. Its unknown row costs unseen characters 2.45 bits more than the count system gave them; the pixel lexicon leaves them where they were. A lexicon that reads shapes is safe on characters it has never met, which is the practical content of `parts_determine_signs`.
* After 2²¹ targets of training neither correction has learned anything the counts, the cache and exact copying did not already have. The frequent bin is where a learned correction should earn its place, and it earns 0.003 to 0.016 bits there.
* Compare with what needed no gradient: copying from the training text gives 0.099 bits at the same size ([E29](corpus_induction_result.md)) and 0.203 at 2²⁶ ([E31](suffix_memory_result.md)).

## Endpoint still open

The compute multiplier against the ten-pass table transformer (endpoint 4) needs that run to finish. After two of its ten passes it stands at 6.885 bits and 9,055 CPU-seconds, far above both arms; it is checkpointed and running ([E11b](zh_long_transformer_protocol.md)).

## Limits

* One training budget (2²¹ targets, an eighth of the E4 schedule), one seed.
* The body is small (width 128, four layers). A larger body trained longer would add more; the test says what this one adds at this cost.
