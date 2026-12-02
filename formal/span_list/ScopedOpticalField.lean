import Mathlib

namespace ScopedOpticalField

/-- At each glyph position the local reader assigns a positive mass and a vector of
field votes. Softmax pooling normalises their product by total mass. Equal
multisets of receptive windows force identical pooled logits for every set of
learned weights, including arbitrary local nonlinearities. -/
noncomputable def pool {W I : Type*} (mass : W → ℝ) (vote : W → I → ℝ)
    (windows : List W) (i : I) : ℝ :=
  (windows.map (fun w => mass w * vote w i)).sum / (windows.map mass).sum

theorem pooled_eq {W I : Type*} {u v : List W} (h : u.Perm v)
    (mass : W → ℝ) (vote : W → I → ℝ) :
    pool mass vote u = pool mass vote v := by
  funext i
  unfold pool
  rw [(h.map (fun w => mass w * vote w i)).sum_eq, (h.map mass).sum_eq]

theorem opposite_requests {W I Y : Type*} {u v : List W} (h : u.Perm v)
    (mass : W → ℝ) (vote : W → I → ℝ) (write : (I → ℝ) → Y)
    {wantedU wantedV : Y} (opposite : wantedU ≠ wantedV) :
    ¬ (write (pool mass vote u) = wantedU ∧ write (pool mass vote v) = wantedV) := by
  intro ⟨a, b⟩
  exact opposite (a.symm.trans ((congrArg write (pooled_eq h mass vote)).trans b))

/-- A field that reads the same intervening ink in both requests preserves a
specific fraction of a prior scope cue. The intervening signs can be arbitrary. -/
def through (decay : ℝ) (s : ℝ) (ink : List ℝ) : ℝ :=
  ink.foldl (fun x i => decay * x + (1 - decay) * i) s

theorem remaining_contrast (decay : ℝ) (a b : ℝ) (ink : List ℝ) :
    through decay a ink - through decay b ink = decay ^ ink.length * (a - b) := by
  induction ink generalizing a b with
  | nil => simp [through]
  | cons x xs ih =>
    change through decay (decay * a + (1 - decay) * x) xs -
      through decay (decay * b + (1 - decay) * x) xs = _
    rw [ih, List.length_cons, pow_succ]
    ring

#print axioms opposite_requests
#print axioms remaining_contrast
end ScopedOpticalField
