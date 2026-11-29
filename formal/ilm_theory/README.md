# ILM theory in Lean 4

Machine-checked finite results for [What a visual reader must keep, and what makes it write meaning](../../references/ilm_theory.md).

| Module | Content |
|---|---|
| `IlmTheory/Information.lean` | Gibbs inequality (strict and equality forms), log-loss = entropy + KL, accuracy from entropy, meaning versus reference loss, excess risk of a representation = I(Y;X\|R), sufficiency both ways, lossless rendering adds no information |
| `IlmTheory/Tilt.lean` | exponential tilt of a local predictor: support, ceiling, tightness, compensation identity, page-blind and page-aware ceilings, exact page-use gap, exchanged-page over-statement, presence-only bound, mixtures cannot sharpen, novelty route |
| `IlmTheory/Superposition.lean` | rearrangement versus superposed ink, order code ≥ k!, binary sums collide, 2σ separation, the exact bins of `Print.descriptor` |
| `IlmTheory/Specimen.lean` | invariant state cannot serve specimen requests (≥ log 2), invariant code + source pointer serves both |
| `IlmTheory/Autonomy.lean` | feedback identity theorem, separator counterexample, killed-chain reliability bound |
| `IlmTheory/Intervention.lean` | mirrored premise pairs, both-correct ≤ flips, memorisation capacity |

```bash
lake exe cache get   # Mathlib v4.12.0 build cache
lake build
lake env lean Audit.lean   # every central theorem: propext, Classical.choice, Quot.sound only
```

Toolchain: `leanprover/lean4:v4.12.0` (same as the other proofs in `formal/`), Mathlib tag `v4.12.0`, pinned in `lake-manifest.json`. No `sorry`, `admit` or custom axiom. The recorded audit output is [`references/evidence/ilm_theory_axioms.txt`](../../references/evidence/ilm_theory_axioms.txt).
