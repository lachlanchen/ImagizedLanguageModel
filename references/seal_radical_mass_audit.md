# Exact probability of a rendered Shuowen opening

One opening can receive probability from several radical and template pairs. The writer must add these probabilities before choosing its text. For example, suppose two equally likely radicals each have five training openings, three using the variable template and two giving the same literal 同也. Smoothing toward the pooled template frequencies preserves the 3:2 proportions in each radical. The two variable routes produce different texts with probability 3/10 each. The two routes to 同也 contribute 1/5 each, so 同也 wins with probability 2/5. [Executable fixtures](../tests/test_seal_radical_mass.py)

Let C(r,t) be the number of FIT entries with radical r and template t, nᵣ their total for r, and p₀(t) the fraction of all entries with template t. Let B(r,t) bind every variable occurrence to r. The final 也 stays literal even when the heading itself is 也. For the pictured crop's radical distribution q, each route contributes q(r)[C(r,t)+8p₀(t)]/(nᵣ+8). For fixed r the conditional masses sum to one because their numerators sum to nᵣ+8. Collecting the routes by rendered text preserves that mass, and mixing the radical distributions with weights q preserves it again. [Training and rendering rule](seal_radical_writer_protocol.md)

Write β = Σᵣ 8q(r)/(nᵣ+8). For a text g, let L(g) be the total prior mass of literal templates spelling g. Its exact probability is

```text
β L(g)
+ Σ over observed (r,t) with B(r,t)=g        q(r) C(r,t)/(nᵣ+8)
+ Σ over variable (r,t) with B(r,t)=g       8q(r) p₀(t)/(nᵣ+8).
```

A text reached by both sums also receives its literal prior if it has one. The second sum needs only observed count entries. The third needs only variable templates and positive-weight radicals. For every text untouched by either sum, the probability is βL(g). To find every MAP tie it suffices to compare the corrected texts and all untouched literal texts with the largest prior count. Sorting their UTF-8 encodings resolves a tie by the production rule. The scoped Lean 4.12 module checks conditional normalization, whole-text normalization, the three-term identity and the maximum bound. Its four declarations use only `propext`, `Classical.choice` and `Quot.sound`. [Lean proof](../formal/ilm_theory/IlmTheory/RadicalSurface.lean) · [Kernel audit](evidence/seal_radical_mass_audit/axioms.txt)

The independent verifier converts the supplied binary64 radical weights to rational numbers and normalizes their exact sum. One implementation enumerates every positive radical paired with every template, sums integer route weights by rendered spelling and retains a common denominator. A second computes the three terms above using counts, a common multiple of the smoothing denominators, and a sorted list of literal priors. Cross-multiplication compares each text's probability exactly. Production receives the original binary64 vector. [Verifier](../scripts/verify_seal_radical_mass.py) · [Registered FIT replay](seal_radical_mass_audit_protocol.md)

## Measured FIT agreement

The independent count reconstruction matched the writer's 5,626 training entries, 474 radicals, 4,303 templates and 5,020 observed radical/template pairs. Of the templates, 3,572 were literal and 731 contained a variable. The same 348,750 whole texts resulted from the independently bound vocabulary and the deployed model. On the first 16 original FIT crops, each input assigned positive weight to every radical. For every crop the exact sparse and fully enumerated sums agreed on **all 348,750 texts**, with total mass exactly one. Production agreed on all 16 selected strings and on every first-place tie. Seven crops had two equally probable winners. The largest absolute difference from an exact surface probability rounded to binary64 was 3.47 × 10⁻¹⁸. The largest floating total-mass error was 2.22 × 10⁻¹⁶. [Crop-level results and source hashes](evidence/seal_radical_mass_audit/fit16.json)

| Calculation from a resident radical vector | Median time per crop, one CPU core |
| --- | ---: |
| Exact integer enumeration of 2,039,622 routes to a full distribution | 1.224 s |
| Exact sparse corrections and all MAP ties | 0.591 s |
| Same sparse calculation including expansion of the full distribution | 0.620 s |
| Deployed binary64 full distribution | 3.86 ms |

Each sparse calculation visited 5,020 observed routes and 346,494 variable-prior routes. All 348,750 surfaces received a correction on these crops. Pooling the literal priors reduced repeated route arithmetic even with every text represented. Times cover the distribution computation from an already encoded crop. The complete verification used 43.194 CPU seconds with zero swap. These FIT comparisons establish numerical agreement for the supplied radical weights. They do not measure whether the inferred heading or dictionary meaning is correct on a new crop. [Replay](../scripts/replay_seal_radical_mass.py)
