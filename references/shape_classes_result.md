# E23: shape classes in a learner that only counts (result)

**By the registered rule the radical classes pay: all three intervals exclude zero. The gain is 0.003 bits per character overall and 0.03 bits on characters seen fewer than 10 times, which is too small to matter. A count learner does not get from radical classes what a pixel reader gets from shape.**

[Protocol, registered before any code](shape_classes_protocol.md) · evidence: [`result.json`](evidence/e23_shape_classes/result.json) · code: [`scripts/e23_shape_classes.py`](../scripts/e23_shape_classes.py)

| Test bits per character | All | Never seen | Seen 1–9 times | Seen 10–99 | Seen ≥ 100 |
|---|---:|---:|---:|---:|---:|
| Targets | 262,144 | 264 | 584 | 4,150 | 257,146 |
| E14 count system (refitted; reproduces the frozen result to 10⁻⁶ bits) | 5.860 | 10.942 | 14.754 | 11.357 | 5.746 |
| + radical classes | 5.857 | 10.933 | 14.721 | 11.338 | 5.743 |
| + shuffled classes (control) | 5.859 | 10.940 | 14.737 | 11.353 | 5.745 |

| Paired difference | All | Seen fewer than 10 times |
|---|---|---|
| Radical classes − E14 | −0.0030 [−0.0049, −0.0016] | −0.026 [−0.039, −0.006] |
| Shuffled classes − E14 | −0.0009 [−0.0024, +0.0002] | −0.012 [−0.023, +0.002] |
| Radical − shuffled | −0.0022 [−0.0030, −0.0010] | −0.013 [−0.024, −0.006] |

* **Registered decision: shape classes pay in a count learner** (overall, on rare characters, and against the shuffled control, each with an upper bound below 0).
* **The rule had no threshold on size, and it should have had one.** A gain of 0.003 bits does not justify a fourth expert. About a third of it survives shuffling, so it is partly the benefit of any coarser backoff.
* **Why so little.** The class of the next character is poorly predicted by the classes of the last three, and within a class an unseen member still has to be picked from dozens. The pixel reader of E4 gained 20 bits on unseen characters because it learned, by gradient, which features of a shape predict behaviour; a fixed partition by radical carries only a little of that.
* Cost: 37 CPU-seconds for all three systems.
