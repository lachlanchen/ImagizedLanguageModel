# Page-tilted local memory writer (PTLM v1): result

**The registered primary endpoint failed, so the page tilt is abandoned as the route to absent-word meaning.** The same system does deliver two other things.

* **It beats the local count rule overall.** It writes the exact next run on 21.7 % of 89,088 targets in 64 fresh books, against 19.5 % for the count rule (difference +2.2 points, 95 % book-bootstrap interval +2.0 to +2.5).
* **Its phrase coherence is above one.** Teacher-forced κ is 1.04, against 0.98 for the earlier visual writer.

On words absent from the page, the page-aware writer is worse than its page-blind twin by 0.145 nats per target (interval 0.140–0.150). It is also 1.9 points worse than the untrained base on absent exact match.

The diagnosis follows from the theory's support results. A multiplicative correction can only reweight what the base already supports. Rare page words, mostly names, receive base mass near e⁻¹⁹, and no learned bounded correction reaches them. Copying them needs an additive pointer route with real base mass, which the released writer has.

[Protocol, registered before any fitting](ptlm_v1_protocol.md) · [All endpoints](evidence/ptlm_v1/results.json) · [Data receipt](evidence/ptlm_v1/data.json) · [Original output pixels](evidence/ptlm_v1/outputs.zip) · [Per-target arrays](evidence/ptlm_v1/teacher_forced.npz) · [Theory](ilm_theory.md)

## What was run

The experiment ran on one 4-core CPU with no GPU, exactly as registered.

* **Data:**
  * 64 held books (H) and 240 tilt-training books (T), all from the 418 books of the pinned LAMBADA shard that no earlier registered experiment had used.
  * 640 memory books (M) holding 39.1 M runs. Their visual-run memory occupies 2.15 GB.
  * 14,319 tilt-training windows and 3,072 held windows, each a 192-run page plus a 32-run segment, giving 89,088 held targets.
* **Model:** 350,964 parameters. Letter cells pass through a CNN, then an order-preserving run encoder, then a causal 2-layer transformer with page cross-attention. There are no word-embedding rows.
* **Training:** both arms ran 894 identical AdamW updates (2 epochs) on 829,632 target exposures, in 155.1 s (aware) and 153.3 s (blind).
* **Separator check:** separator prediction is 85 % accurate teacher-forced on in-candidate targets, so self-fed histories carry predicted punctuation.
* **Rendering fidelity:** the run/separator tokenizer agrees with rendering by the deployed `Print` face and scanning by `Print.scan` (unit test).

## Results on 64 fresh books

| 89,088 targets (46,438 in the history, 42,650 absent) | A base | B aware | C blind | count rule |
|---|---:|---:|---:|---:|
| Exact next run, all | 17,229 (19.3 %) | **19,308 (21.7 %)** | 19,277 (21.6 %) | 17,328 (19.5 %) |
| Exact, target absent from history | 4,224 (9.9 %) | 3,412 (8.0 %) | **4,279 (10.0 %)** | 4,022 (9.4 %) |
| Exact, target in history | 13,005 (28.0 %) | **15,896 (34.2 %)** | 14,998 (32.3 %) | 13,306 (28.7 %) |
| Log-loss, all (nats) | 5.334 | **5.080** | 5.191 | — |
| Log-loss, absent | 6.719 | 6.837 | **6.692** | — |
| Log-loss, in history | 4.063 | **3.465** | 3.812 | — |
| Teacher-forced κ = P(next ✓ ∣ ✓)/P(✓) | 1.15 | 1.04 | 1.04 | 1.12 |

| Self-fed from position 16, 3,072 prefixes | A | B | C | count rule | released visual writer |
|---|---:|---:|---:|---:|---:|
| Exact first run | 564 | **661** | 637 | 555 | 411 |
| Exact first run, absent (1,467 prefixes) | **125** | 108 | 121 | 118 | 16 |
| Exact two runs | 121 | **134** | 131 | 122 | 25 |
| Exact three runs | 12 | **22** | **22** | 12 | 1 |

The released visual writer (`models/optical_passage_selector/intact`) ran on the same prefixes with its own 96-run input.

## Registered decision

| Criterion (fixed before fitting) | Result | |
|---|---|---|
| Primary: C − B absent log-loss, lower bound > 0.02 nats | −0.145 [−0.150, −0.140] | **fails** |
| B − A absent exact, lower bound > 0 | −1.9 points [−2.1, −1.7] | **fails** |
| B ≥ count rule, all-target exact | +2.2 points [+2.0, +2.5] | passes |
| κ for B > 1 | 1.04 | passes |
| Referent edits, both-correct B − C > 0 | 0 vs 0 of 216 pairs | **fails** |

**Abandonment rule triggered:** the primary upper bound is below 0.02. The gain of B over A is reported as lexical-memory engineering, not as evidence of meaning.

## Meaning probes

* **Referent edits:** 216 pairs. A rare run occurs at least twice on the page, and every occurrence is replaced by another rare run. Every arm, including the count rule, writes 0 originals and 0 substitutes correctly; B changes its answer on 4 pairs. The same holds teacher-forced: 0/281 qualifying targets are correct for every arm. These targets are almost all names unseen in memory.
* **Balanced COPA:** 500 mirrored pairs. Both-correct pairs: A 25, B 50, C 55. Items correct of 1,000: 349, 474 and 488. All three are below an independent fair coin, which expects 125 both-correct pairs and 500 items. No arm shows causal premise use.
* **LAMBADA test:** 5,153 passages, 4,269 with the target in the passage. A 0, B 2, C 0, count rule 0. For comparison, the earlier pointer-mixture visual writer recovered 590 of 3,949 eligible passages.

## Free writing

128 prefixes, 30 runs each, with predicted separators fed back. Original pixels are in `outputs.zip`.

| | A | B | C | B without provenance mask |
|---|---:|---:|---:|---:|
| Runs copied from the source page | 54 % | 76 % | 63 % | 76 % |
| Repeated trigram rate | 26 % | **8.0 %** | 8.6 % | 18 % |
| Distinct runs | 60 % | 68 % | 70 % | 58 % |
| Newly spelled runs | 0 % | 0 % | 0 % | 0 % |

The provenance mask halves repetition (18 % to 8.0 %), confirming hypothesis H5 of the theory: the copy route reading the writer's own output drives the repetition loop. The candidate set had no spelling beam, so no arm wrote a new spelling.

Example (B, original pixels, `free30/B_000.png`): context *…the rough shelters of the dog chief's wards in their* → *own way of doing things that aren't the only one who knew the truth of the matter was that she wasn't a good idea to go*. It is locally fluent and globally incoherent.

## Why the primary endpoint failed, and a flaw in the endpoint itself

1. **The tilt can only reweight the base.** On LAMBADA, present targets get +1 to +5 nats of correction, but their base log-mass is −8 to −19 (for example *hastin*, log b = −18.8, raised only to −14.2). By `tilt_support` a tilt cannot create support. Here the support exists but is exponentially small, and a bounded linear correction does not reach it. The present-target gain of B over C (+0.347 nats) comes from frequent page words.
2. **Restricting to absent targets conditions on the outcome.** A predictor that correctly expects copying puts mass on page words, so on outcomes that happen to be absent it must lose. The theory's statement that restriction to absent targets "removes the copy confound" was wrong. `optimal_gap` concerns the expected loss over all targets; there the aware twin wins by 0.111 nats (5.191 − 5.080). The registered failure stands. The correct absent-word measure conditions the prediction, not the outcome: the probability of the target among candidates *not* in the history.
3. **The next bounded change** is to put a page pointer into the base measure, b = (1 − ε − γ)q₀ + γ·copy + ε·s, with a learned gate γ and pointer attention. Rare page words then receive real base mass, and the tilt sharpens frequent continuations. This keeps the mixture where support is needed (`mixture_novel_bound`) and the product where sharpening is needed (`tilt_can_sharpen`).

## Costs

| | Training | Parameters | Storage |
|---|---|---|---|
| Visual-run memory | built in about 64 s on CPU | — | 2.15 GB |
| Tilt (per arm) | about 155 s on 3 CPU threads | 350,964 | — |
| Evaluation | 382 s for every endpoint | — | — |

No efficiency claim is made.
