import Mathlib

/-!
# Exchange twins: who performs the action, and what a verdict on a twin identifies

Two questions from the workstation (2 December 2026, night).

1. A writer turned "the band left for their next destination" into "the band was left". Both clauses have a subject
   and a finite verb, so a score made of the chances that each role is present cannot tell them apart. What can?
   A score that compares, role by role, the image that fills the role in the source with the image that fills it in
   the answer. Its lead over any rearrangement of the fillers is half the summed squared distances between what should
   fill each role and what does (`score_self_sub_rearranged`). With a role reader that mistakes two roles with chance
   δ on the source and δ' on the answer, the lead of the faithful answer over the exchanged one is
   `(1 - 2δ)(1 - 2δ') ‖a - b‖²` (`soft_exchange_margin`). The lead is positive exactly when the images differ
   and the two error rates are both below one half or both above one half. Exchanging the page preserves the margin.
   The formula applies to any two image vectors. A reader whose role weights depend on the word alone is blind to every reordering
   (`order_free_reader_blind`), and presence of roles is blind to every exchange (`presence_blind`).

2. Two reviewers who share a bias agree. Does their agreement say the answers preserve the relation, or only that
   they read well? Their joint verdicts cannot say (`agreement_does_not_identify`: two worlds with the same table of
   verdicts, in one every verdict is right, in the other no answer is faithful). What does separate the two is a twin:
   the same answer shown beside its own source and beside a source whose relation is exchanged. Whatever in the
   verdict depends on the answer alone is the same on both and cancels; the difference of acceptance is
   `λ (1 - 2e)` for a faithful answer, whatever the fluency term (`own_twin_gap`), and over a set of answers it is
   `λ (1 - 2e) (p_F - p_T)` (`mean_gap`). It is zero for a judge that follows a prior over answers (`prior_gap_zero`).
   Answers faithful to neither page are invisible to it (`neither_is_invisible`): their share needs an adjudication
   from outside.
-/

namespace IlmTheory.Exchange

open Matrix BigOperators

section Roles

variable {R n : Type*} [Fintype R] [Fintype n]

/-- The score of an answer against a source: for every role, the inner product of the image that fills the role in
the source with the image that fills it in the answer. -/
def score (x y : R → n → ℝ) : ℝ := ∑ r, x r ⬝ᵥ y r

/-- The squared length of an image. -/
def sq (v : n → ℝ) : ℝ := v ⬝ᵥ v

omit [Fintype R] in
theorem sq_nonneg (v : n → ℝ) : 0 ≤ sq v := Finset.sum_nonneg (fun i _ => mul_self_nonneg (v i))

omit [Fintype R] in
theorem sq_eq_zero_iff (v : n → ℝ) : sq v = 0 ↔ v = 0 := dotProduct_self_eq_zero

omit [Fintype R] in
/-- Two images are apart exactly when they differ. -/
theorem sq_sub_pos_iff (a b : n → ℝ) : 0 < sq (a - b) ↔ a ≠ b := by
  constructor
  · intro h hab
    rw [hab, sub_self] at h
    have : sq (0 : n → ℝ) = 0 := (sq_eq_zero_iff _).2 rfl
    linarith
  · intro h
    have h0 : sq (a - b) ≠ 0 := fun h0 => h (sub_eq_zero.1 ((sq_eq_zero_iff _).1 h0))
    exact lt_of_le_of_ne (sq_nonneg _) (Ne.symm h0)

/-- The fillers rearranged among the roles (role `r` filled by what should fill role `σ r`): the faithful answer
leads by half the summed squared distances between what should fill each role and what does. -/
theorem score_self_sub_rearranged (x : R → n → ℝ) (σ : Equiv.Perm R) :
    score x x - score x (fun r => x (σ r)) = (1 / 2) * ∑ r, sq (x r - x (σ r)) := by
  unfold score sq
  have h : ∑ r, x (σ r) ⬝ᵥ x (σ r) = ∑ r, x r ⬝ᵥ x r := Equiv.sum_comp σ (fun r => x r ⬝ᵥ x r)
  have e : ∀ r, (x r - x (σ r)) ⬝ᵥ (x r - x (σ r))
      = x r ⬝ᵥ x r - 2 * (x r ⬝ᵥ x (σ r)) + x (σ r) ⬝ᵥ x (σ r) := by
    intro r
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm (x (σ r)) (x r)]
    ring
  rw [Finset.sum_congr rfl (fun r _ => e r), Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, h]
  ring

/-- No rearrangement of the fillers scores above the faithful answer. -/
theorem rearranged_le (x : R → n → ℝ) (σ : Equiv.Perm R) : score x (fun r => x (σ r)) ≤ score x x := by
  have h := score_self_sub_rearranged x σ
  have h0 : 0 ≤ ∑ r, sq (x r - x (σ r)) := Finset.sum_nonneg (fun r _ => sq_nonneg _)
  linarith

/-- A rearrangement ties with the faithful answer only if it changes no role's filler. -/
theorem rearranged_eq_iff (x : R → n → ℝ) (σ : Equiv.Perm R) :
    score x (fun r => x (σ r)) = score x x ↔ ∀ r, x (σ r) = x r := by
  have h := score_self_sub_rearranged x σ
  constructor
  · intro heq r
    have h0 : ∑ r, sq (x r - x (σ r)) = 0 := by linarith
    have hr := (Finset.sum_eq_zero_iff_of_nonneg (fun r _ => sq_nonneg (x r - x (σ r)))).1 h0 r (Finset.mem_univ r)
    exact (sub_eq_zero.1 ((sq_eq_zero_iff _).1 hr)).symm
  · intro hall
    have : (fun r => x (σ r)) = x := funext hall
    rw [this]

/-- A rearrangement that changes some role's filler scores strictly below the faithful answer. -/
theorem rearranged_lt (x : R → n → ℝ) (σ : Equiv.Perm R) (r : R) (hr : x (σ r) ≠ x r) :
    score x (fun r => x (σ r)) < score x x := by
  refine lt_of_le_of_ne (rearranged_le x σ) (fun heq => hr ((rearranged_eq_iff x σ).1 heq r))

omit [Fintype R] in
/-- Two participants exchanged between two roles: the faithful answer leads by the squared distance of their
images. Nothing in the lead refers to whether either image was met before. -/
theorem exchange_margin (a b : n → ℝ) : (a ⬝ᵥ a + b ⬝ᵥ b) - (a ⬝ᵥ b + b ⬝ᵥ a) = sq (a - b) := by
  unfold sq
  rw [sub_dotProduct, dotProduct_sub, dotProduct_sub]
  ring

/-- What a role reader that mistakes two roles for each other with chance `δ` puts in them, for a clause whose
first role is filled by `a` and second by `b`: the expected image of each role's filler. -/
def read (δ : ℝ) (a b : n → ℝ) : (n → ℝ) × (n → ℝ) := ((1 - δ) • a + δ • b, δ • a + (1 - δ) • b)

/-- The role-by-role score over two roles. -/
def score2 (p q : (n → ℝ) × (n → ℝ)) : ℝ := p.1 ⬝ᵥ q.1 + p.2 ⬝ᵥ q.2

omit [Fintype R] in
/-- With role readers of error `δx` on the source and `δy` on the answer, the faithful answer leads the exchanged
one by `(1 - 2δx)(1 - 2δy)` times the squared distance of the two participants' images. -/
theorem soft_exchange_margin (δx δy : ℝ) (a b : n → ℝ) :
    score2 (read δx a b) (read δy a b) - score2 (read δx a b) (read δy b a)
      = (1 - 2 * δx) * (1 - 2 * δy) * sq (a - b) := by
  unfold score2 read sq
  simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, sub_dotProduct, dotProduct_sub,
    smul_eq_mul]
  rw [dotProduct_comm b a]
  ring

omit [Fintype R] in
/-- The sufficient condition: both readers better than chance and two different images. -/
theorem soft_margin_pos (δx δy : ℝ) (a b : n → ℝ) (hx : δx < 1 / 2) (hy : δy < 1 / 2) (hab : a ≠ b) :
    score2 (read δx a b) (read δy b a) < score2 (read δx a b) (read δy a b) := by
  have h := soft_exchange_margin δx δy a b
  have hs := (sq_sub_pos_iff a b).2 hab
  have : 0 < (1 - 2 * δx) * (1 - 2 * δy) * sq (a - b) :=
    mul_pos (mul_pos (by linarith) (by linarith)) hs
  linarith

omit [Fintype R] in
/-- A reader at chance on the answer cannot tell the exchange, whatever the images. -/
theorem chance_reader_margin_zero (δx : ℝ) (a b : n → ℝ) :
    score2 (read δx a b) (read (1 / 2) a b) = score2 (read δx a b) (read (1 / 2) b a) := by
  have h := soft_exchange_margin δx (1 / 2) a b
  have : (1 - 2 * δx) * (1 - 2 * (1 / 2 : ℝ)) * sq (a - b) = 0 := by ring
  linarith

omit [Fintype R] in
/-- If the reader is better than chance on the source and the lead is positive, the reader of the answer is better
than chance and the images differ: the condition is also necessary. -/
theorem soft_margin_pos_only_if (δx δy : ℝ) (a b : n → ℝ) (hx : δx < 1 / 2)
    (h : score2 (read δx a b) (read δy b a) < score2 (read δx a b) (read δy a b)) : δy < 1 / 2 ∧ a ≠ b := by
  have hm := soft_exchange_margin δx δy a b
  have hpos : 0 < (1 - 2 * δx) * (1 - 2 * δy) * sq (a - b) := by linarith
  have hs := sq_nonneg (a - b)
  have hx' : 0 < 1 - 2 * δx := by linarith
  constructor
  · by_contra hc
    push_neg at hc
    have : (1 - 2 * δx) * (1 - 2 * δy) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hx'.le (by linarith)
    have := mul_nonpos_of_nonpos_of_nonneg this hs
    linarith
  · intro hab
    rw [hab, sub_self] at hpos
    have : sq (0 : n → ℝ) = 0 := (sq_eq_zero_iff _).2 rfl
    rw [this, mul_zero] at hpos
    exact lt_irrefl _ hpos

omit [Fintype R] in
/-- The lead on the exchanged page is the lead on the page: the decision does not depend on which participant
stands where, so one page of each exchanged pair tests both. -/
theorem margin_same_on_exchanged_page (δx δy : ℝ) (a b : n → ℝ) :
    score2 (read δx b a) (read δy b a) - score2 (read δx b a) (read δy a b)
      = score2 (read δx a b) (read δy a b) - score2 (read δx a b) (read δy b a) := by
  rw [soft_exchange_margin, soft_exchange_margin]
  have : sq (b - a) = sq (a - b) := by
    unfold sq
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub]
    ring
  rw [this]

omit [Fintype n] in
/-- The image a reader puts in role `r` when its weight for a role depends on the word alone: a sum over the
words of the clause. -/
def roleImage {ι : Type*} (ρ : ι → R → ℝ) (φ : ι → n → ℝ) (w : List ι) (r : R) : n → ℝ :=
  (w.map (fun i => ρ i r • φ i)).sum

omit [Fintype R] [Fintype n] in
/-- A reader whose role weights depend on the word alone gives every reordering of a clause the same role images,
so no score computed from them can tell an exchange of two participants. -/
theorem order_free_reader_blind {ι : Type*} (ρ : ι → R → ℝ) (φ : ι → n → ℝ) {w w' : List ι} (h : w.Perm w') :
    roleImage ρ φ w = roleImage ρ φ w' := by
  funext r
  exact (h.map _).sum_eq

omit [Fintype R] [Fintype n] in
/-- Presence of roles is blind to every exchange: if every role is filled, it is filled after any rearrangement. -/
theorem presence_blind {ι : Type*} (y : R → Option ι) (σ : Equiv.Perm R) (h : ∀ r, (y r).isSome = true) :
    (fun r => (y (σ r)).isSome) = fun r => (y r).isSome := by
  funext r
  rw [h (σ r), h r]

end Roles

section Judges

/-- The chance that a judge accepts an answer. With share `lam` it judges whether the answer preserves the
relation of the source beside it, and errs with chance `e`; otherwise it judges the answer alone and accepts with
chance `f` (a prior over answers: fluency, style, length, anything that does not look at the source's relation). -/
def accept (lam e f : ℝ) (truth : Bool) : ℝ := (1 - lam) * f + lam * (if truth then 1 - e else e)

/-- The same answer beside its own source and beside the exchanged twin: the acceptance differs by `lam (1 - 2e)`,
whatever the part that depends on the answer alone. -/
theorem own_twin_gap (lam e f : ℝ) : accept lam e f true - accept lam e f false = lam * (1 - 2 * e) := by
  unfold accept
  simp only [if_true, Bool.false_eq_true, if_false]
  ring

/-- A judge that follows a prior over answers accepts the same answer equally beside either source. -/
theorem prior_gap_zero (e f : ℝ) (t t' : Bool) : accept 0 e f t = accept 0 e f t' := by
  unfold accept
  simp

/-- Over answers faithful to their own page (share `pF`), to the twin (`pT`) and to neither (`pN`), each kind with
its own fluency, the mean difference of acceptance between own source and twin is `lam (1 - 2e) (pF - pT)`. -/
theorem mean_gap (lam e fF fT fN pF pT pN : ℝ) :
    pF * (accept lam e fF true - accept lam e fF false) + pT * (accept lam e fT false - accept lam e fT true)
      + pN * (accept lam e fN false - accept lam e fN false) = lam * (1 - 2 * e) * (pF - pT) := by
  unfold accept
  simp only [if_true, Bool.false_eq_true, if_false]
  ring

/-- Two judges that share the same prior over answers: the shared part cancels in each judge's gap and in their
mean. -/
theorem shared_prior_cancels (lam₁ e₁ lam₂ e₂ f : ℝ) :
    ((accept lam₁ e₁ f true + accept lam₂ e₂ f true) - (accept lam₁ e₁ f false + accept lam₂ e₂ f false)) / 2
      = (lam₁ * (1 - 2 * e₁) + lam₂ * (1 - 2 * e₂)) / 2 := by
  unfold accept
  simp only [if_true, Bool.false_eq_true, if_false]
  ring

/-- Calibration: on twins built so that every answer is faithful to its own page the gap is the judge's own
`lam (1 - 2e)`; dividing the gap on a writer's answers by it gives `pF - pT`. -/
theorem calibrated_gap (lam e pF pT g gcal : ℝ) (hcal : gcal = lam * (1 - 2 * e))
    (hg : g = lam * (1 - 2 * e) * (pF - pT)) (h0 : gcal ≠ 0) : g / gcal = pF - pT := by
  rw [hg, hcal]
  rw [hcal] at h0
  field_simp

/-- Answers faithful to neither page do not move the gap: two sets of answers with different shares of faithful
answers have the same gap under every judge. Their share needs an adjudication from outside. -/
theorem neither_is_invisible :
    ∃ pF pT pN pF' pT' pN' : ℝ, 0 ≤ pF ∧ 0 ≤ pT ∧ 0 ≤ pN ∧ 0 ≤ pF' ∧ 0 ≤ pT' ∧ 0 ≤ pN' ∧
      pF + pT + pN = 1 ∧ pF' + pT' + pN' = 1 ∧ pF ≠ pF' ∧
      ∀ lam e : ℝ, lam * (1 - 2 * e) * (pF - pT) = lam * (1 - 2 * e) * (pF' - pT') := by
  refine ⟨1 / 2, 0, 1 / 2, 3 / 4, 1 / 4, 0, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> norm_num

/-- A world: the chance of each (truth, first verdict, second verdict). In this one half the answers are
faithful and both reviewers are always right. -/
noncomputable def worldRight : Bool × Bool × Bool → ℝ := fun p => if p.1 = p.2.1 ∧ p.2.1 = p.2.2 then 1 / 2 else 0

/-- In this one no answer is faithful, and both reviewers accept exactly the half that reads well. -/
noncomputable def worldFluent : Bool × Bool × Bool → ℝ := fun p => if p.1 = false ∧ p.2.1 = p.2.2 then 1 / 2 else 0

/-- Agreement does not identify: the two worlds give the same chance to every pair of verdicts, the reviewers
agree always in both, in the first every verdict is right and half the answers are faithful, in the second no
answer is faithful. -/
theorem agreement_does_not_identify :
    (∀ v₁ v₂ : Bool, worldRight (true, v₁, v₂) + worldRight (false, v₁, v₂)
        = worldFluent (true, v₁, v₂) + worldFluent (false, v₁, v₂)) ∧
    (∀ t v₁ v₂ : Bool, v₁ ≠ v₂ → worldRight (t, v₁, v₂) = 0 ∧ worldFluent (t, v₁, v₂) = 0) ∧
    (∀ t v₁ v₂ : Bool, worldRight (t, v₁, v₂) ≠ 0 → v₁ = t ∧ v₂ = t) ∧
    (∑ v₁ : Bool, ∑ v₂ : Bool, worldRight (true, v₁, v₂) = 1 / 2) ∧
    (∑ v₁ : Bool, ∑ v₂ : Bool, worldFluent (true, v₁, v₂) = 0) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro v₁ v₂
    cases v₁ <;> cases v₂ <;> simp [worldRight, worldFluent]
  · intro t v₁ v₂ h
    cases t <;> cases v₁ <;> cases v₂ <;> simp_all [worldRight, worldFluent]
  · intro t v₁ v₂ h
    cases t <;> cases v₁ <;> cases v₂ <;> simp_all [worldRight]
  · simp [worldRight, Fintype.sum_bool]
  · simp [worldFluent, Fintype.sum_bool]

end Judges

end IlmTheory.Exchange
