# E81 result: far signs still add at a finer grain, except for a small part that lies in pairs

Protocols: [interactions_finer_grain_protocol.md](interactions_finer_grain_protocol.md) (E81) and [interactions_finer_grain_calibration_protocol.md](interactions_finer_grain_calibration_protocol.md) (E81c, the calibration, registered after E81's pair measurements by place had been seen and before any planted stream was made). Frozen evidence: `references/evidence/e81_interactions_finer_grain/` (`partial.jsonl`, `result.json`; `calibration_partial.jsonl`, `calibration.json`). Scripts: `scripts/e81_interactions_finer_grain.py`, `scripts/e81c_planted_interaction.py`. Run on 3 December 2026 on one thread at the lowest priority while E71 trained and E80b ran on the same machine; a few minutes of processor time and 1.6 GB, far inside the registered ceiling.

## What was done

MiniMind's token stream, 2^28 tokens to fit, the next 2^22 to choose the back-off, the next 2^22 to score. For two past signs at distances i < j, the best model that is a term for each sign (iterative proportional fitting) against the table of the two together backed off to that model; the part that needs both is the loss of the first minus the loss of the second. Kinds are the first turns of each token's path in the learner's tree: 62 kinds by place (six turns, the bridge to the frozen development measurement), 236 kinds by place and 247 kinds by topic (eight turns). The floor is the same estimate with the farther sign's stream permuted. For three past signs at 32 kinds: a sum of three terms, a model with every pair of the three, and the table of three backed off to the pairs model.

## Pairs

Bits a sign that the two tell together, and the part of it that needs both (share in brackets). Standard errors of the part that needs both are at most 0.0009 bits near and 0.0001 far.

| signs back | 62 kinds by place | 236 kinds by place | 247 kinds by topic |
|---|---|---|---|
| 1, 2 | 0.586, 0.270 (46%) | 2.114, 1.106 (52%) | 2.193, 0.914 (42%) |
| 2, 3 | 0.246, 0.106 (43%) | 1.018, 0.612 (60%) | 1.197, 0.517 (43%) |
| 3, 4 | 0.127, 0.050 (40%) | 0.583, 0.356 (61%) | 0.804, 0.319 (40%) |
| 4, 6 | 0.056, 0.016 (29%) | 0.278, 0.138 (50%) | 0.530, 0.136 (26%) |
| 6, 8 | 0.034, 0.009 (26%) | 0.165, 0.072 (43%) | 0.421, 0.085 (20%) |
| 8, 12 | 0.019, 0.002 (9%) | 0.085, 0.016 (19%) | 0.337, 0.029 (9%) |
| 12, 16 | 0.013, 0.001 (7%) | 0.064, 0.008 (13%) | 0.306, 0.021 (7%) |
| 16, 24 | 0.010, none found | 0.050, 0.0020 (4.0%) | 0.281, 0.0080 (2.9%) |
| 24, 32 | 0.010, none found | 0.046, 0.0012 (2.6%) | 0.265, 0.0065 (2.4%) |
| 32, 48 | 0.010, none found | 0.042, none found | 0.250, 0.0043 (1.7%) |
| 48, 64 | 0.008, none found | 0.036, none found | 0.227, 0.0037 (1.6%) |

With the farther sign permuted the estimator reports exactly zero at every pair and grain: the development stretch prefers the plain sum to every backed-off table.

## Three signs, 32 kinds

Bits the three tell; the part a sum of three terms cannot tell; of that, the part that needs all three (share of what the three tell in brackets).

| signs back | by place | by topic |
|---|---|---|
| 1, 2, 3 | 0.468; 0.261 (56%); 0.139 (30%) | 0.748; 0.278 (37%); 0.109 (15%) |
| 1, 2, 4 | 0.367; 0.168 (46%); 0.066 (18%) | 0.674; 0.202 (30%); 0.059 (9%) |
| 1, 4, 8 | 0.187; 0.024 (13%); 0.006 (3%) | 0.506; 0.072 (14%); 0.010 (2%) |
| 1, 8, 16 | 0.156; 0.005 (3%); 0.000 | 0.453; 0.040 (9%); 0.002 (0.4%) |
| 1, 16, 32 | 0.151; 0.003 (2%); none found | 0.435; 0.031 (7%); 0.001 (0.2%) |
| 4, 8, 16 | 0.025; 0.001 (6%); none found | 0.261; 0.025 (10%); 0.001 (0.4%) |
| 8, 16, 32 | 0.011; none (−0.0004); none found | 0.224; 0.015 (7%); 0.0001 (0.07%) |
| 16, 32, 64 | 0.008; none (−0.0004); none found | 0.200; 0.011 (5%); none found |

(The two small negative entries are the pairs model scoring 0.0004 bits worse than the sum on the test stretch.)

## Predictions

| | prediction | outcome |
|---|---|---|
| 1 | the bridge: at 62 kinds on the longer stretch, 15 to 60% up to (6,8), under 3% from (16,24) | **held** (26 to 46%; none found) |
| 2 | at 236 kinds by place, at least 20% up to (6,8) | **held** (43 to 61%) |
| 3 | at 236 kinds by place, from (16,24): under 5% and under 0.005 bits | **held** (4.0% and 0.0020 at most) |
| 4 | at 247 kinds by topic, the same two bounds from (16,24) | **failed**: every share is under 3%, but the part that needs both is 0.0080 and 0.0065 bits at (16,24) and (24,32), over the 0.005 registered |
| 5 | the floor within 0.001 bits of zero | **held** (exactly zero) |
| 6 | three near signs need all three (at least 10% at (1,2,3) by place); three far signs do not (under 3% at the three far triples, by place and by topic) | **held** (30%; at most 0.2%) |

Five of six held.

## Decision, by the registered rule

* **"Far signs add" does not stand at 256 kinds as registered**, because prediction 4 failed. By place the interaction is 4.0% and 2.6% of what the two tell at 16 to 24 and 24 to 32 signs and is not found beyond; by topic a part that needs both remains out to 64 signs, 1.6 to 2.9% of what the two tell, 0.004 to 0.008 bits a sign. As the rule says: the article states these distances and sizes; its sentence that keeps or attention over far signs should not pay is withdrawn; and the next learner at scale is to be given a far part that can hold an interaction of pairs.
* **For three signs the registered criterion held**: nothing that needs all three is found among far signs (at most 0.2% of what the three tell). The name the protocol gave that outcome, "a sum is enough for three far signs", says more than was tested and is not used: by topic the pair terms among three far signs carry 5 to 7% of what the three tell (0.011 to 0.015 bits), which a sum alone misses. What held is that **the part a sum misses lies in pairs and not in threes**.

## Calibration (E81c)

At the pair (32, 48), where the estimator reports nothing by place, a share ε of next signs was replaced by a fixed random function of the two past kinds, which plants an interaction spread evenly over all pairs of kinds (the hardest kind for a table to learn).

| ε | 62 kinds: planted, reported | 236 kinds: planted, reported |
|---|---|---|
| 0.0005 | 0.00002, 0 | 0.00004, 0 |
| 0.001 | 0.00006, 0 | 0.00019, 0 |
| 0.002 | 0.00019, 0 | 0.00071, 0.00036 (50%) |
| 0.005 | 0.00108, 0.00074 (68%) | 0.00366, 0.00201 (55%) |
| 0.01 | 0.00390, 0.00346 (89%) | 0.01177, 0.00698 (59%) |
| 0.02 | 0.01339, 0.01285 (96%) | 0.03493, 0.02571 (74%) |
| 0.05 | 0.06150, 0.06092 (99%) | 0.13165, 0.11452 (87%) |

| | prediction | outcome |
|---|---|---|
| 1 | at 62 kinds the detection level is under 0.002 bits | **held** (0.0011) |
| 2 | at 236 kinds the detection level is between 0.002 and 0.02 bits, and a planted interaction under 0.002 is reported at less than half | **failed**: the detection level is 0.0007 bits; the estimator is sharper than predicted |
| 3 | the estimator never over-reports by more than 0.001 bits | **held** (it under-reports at every size) |

So "none found" excludes an evenly spread interaction of more than about 0.001 bits a sign at either grain. And where the estimator does find something at 236 kinds it reports about half to three fifths of an evenly spread interaction below 0.01 bits: the far values in the table above are lower bounds, and an interaction spread that evenly could be up to twice as large.

## What this shows

1. **Near signs interact, more strongly the finer the grain.** Two fifths to three fifths of what the two nearest signs tell needs both at about 240 kinds, and three neighbouring signs need all three for 30% (by place).
2. **The interaction falls steeply with distance at every grain.** By place it is under 5% from 16 signs back and is not found from 32. With eight times the text, the 62-kind grain gives the same picture as the development measurement did.
3. **By topic a small interaction of pairs remains as far as measured**, 2 to 3% of what two far signs tell, and for three far signs 5 to 7%.
4. **Nothing found needs three far signs.** What far signs say beyond a sum is in pairs.

The corresponding mathematics is in `formal/ilm_theory/IlmTheory/Pairs.lean`: a score with no term of three signs is exactly a constant, a linear reading and a quadratic reading of the superposed image (`pairsOnly_iff_quadratic_reading`), and a field of d numbers read quadratically holds pair terms of rank d (`quadratic_reading_of_field`). So the far part that the decision calls for needs no second memory of the past, only a second reading of the field that is already kept.

## What it does not show

It is a measurement over kinds (at most 247), of the kind of the next sign, on one text, and of two and three signs. With more far signs the pair terms accumulate (three signs have three pairs), so the share a sum misses will grow with the number of far signs taken together; it was measured for two and three only. The grain of the single token is beyond any table (2.6 × 10^11 cells for two past tokens): the comparison with a trained network finds an interaction there, on tokens of a passage that return in a new place, which no measurement over kinds can see. And it measures the text, not a learner: whether a quadratic reading of the field can be taught by local steps, and what it gains, is the next registered test for the learner, which cannot be written until the workstation's run (E79) releases the library file its registration binds.
