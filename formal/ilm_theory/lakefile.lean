import Lake
open Lake DSL

/-- Machine-checked finite theory of Imagized Language Modeling.
Pinned to the same Lean release as the other proofs in `formal/`. -/
package ilm_theory

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.12.0"

@[default_target]
lean_lib IlmTheory
