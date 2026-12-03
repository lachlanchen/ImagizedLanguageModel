import IlmTheory.Selector

/-!
# Expected exact-reference gain of an edit

Fix the page evidence available at decision time and its ordered shortlist. A finite
conditional law describes the possible human reference sets at that information.
An answer is accepted if its surface belongs to the set. Keeping and editing can
both be accepted, or neither can. The learned score is evaluated on the same
available actions as the oracle. Only the hypothetical error bound uses the oracle.
-/

namespace IlmTheory.EditUtility

open scoped BigOperators

/-- A finite probability law for references within a decision context, or for
the observable contexts themselves when averaging policy performance. -/
structure Law (Ω : Type*) [Fintype Ω] where
  weight : Ω → ℝ
  nonneg : ∀ x, 0 ≤ weight x
  total : ∑ x, weight x = 1

variable {Ω A : Type*} [Fintype Ω]

def credit (b : Bool) : ℝ := if b then 1 else 0

/-- Expected paired difference against the unchanged sentence. The same reference
outcome is used for the proposed action and the identity action. -/
noncomputable def conditionalGain (law : Law Ω) (accept : Ω → Option A → Bool)
    (action : Option A) : ℝ :=
  ∑ x, law.weight x * (credit (accept x action) - credit (accept x none))

theorem conditional_gain_eq_difference (law : Law Ω) (accept : Ω → Option A → Bool)
    (action : Option A) :
    conditionalGain law accept action =
      (∑ x, law.weight x * credit (accept x action)) -
      ∑ x, law.weight x * credit (accept x none) := by
  simp only [conditionalGain, mul_sub, Finset.sum_sub_distrib]

theorem conditional_gain_eq_selector (law : Law Ω) (accept : Ω → Option A → Bool)
    (action : Option A) :
    conditionalGain law accept action =
      Selector.gain law.weight (fun _ => 1)
        (fun x => credit (accept x action)) (fun x => credit (accept x none)) := by
  simp [conditionalGain, Selector.gain]

@[simp]
theorem keeping_gain_zero (law : Law Ω) (accept : Ω → Option A → Bool) :
    conditionalGain law accept none = 0 := by simp [conditionalGain]

/-- Both the predictor and the true paired gain assign exactly zero to identity. -/
def value (f : A → ℝ) : Option A → ℝ
  | none => 0
  | some a => f a

theorem value_eq_conditional_gain (law : Law Ω) (accept : Ω → Option A → Bool)
    (action : Option A) :
    value (fun a => conditionalGain law accept (some a)) action =
      conditionalGain law accept action := by
  cases action <;> simp [value]

def available (xs : List A) : Option A → Prop
  | none => True
  | some a => a ∈ xs

/-- Identity wins the zero tie. Among positive maxima, the earliest proposal wins. -/
noncomputable def choose (f : A → ℝ) : List A → Option A
  | [] => none
  | a :: xs =>
    let tail := choose f xs
    if 0 < f a ∧ value f tail ≤ f a then some a else tail

theorem choice_available (f : A → ℝ) (xs : List A) : available xs (choose f xs) := by
  induction xs with
  | nil => trivial
  | cons a xs ih =>
    simp only [choose]
    split
    · exact List.mem_cons_self ..
    · cases h : choose f xs with
      | none => trivial
      | some b =>
        rw [h] at ih
        exact List.mem_cons_of_mem a ih

theorem choice_maximizes (f : A → ℝ) (xs : List A) (b : Option A) (hb : available xs b) :
    value f b ≤ value f (choose f xs) := by
  induction xs generalizing b with
  | nil =>
    cases b with
    | none => exact le_rfl
    | some b => exact False.elim (List.not_mem_nil b hb)
  | cons a xs ih =>
    have hz : 0 ≤ value f (choose f xs) := ih none trivial
    simp only [choose]
    split <;> rename_i h
    · cases b with
      | none => exact le_of_lt h.1
      | some b =>
        rcases List.mem_cons.mp hb with hba | hmem
        · subst b; exact le_rfl
        · exact (ih (some b) hmem).trans h.2
    · cases b with
      | none => exact hz
      | some b =>
        rcases List.mem_cons.mp hb with hba | hmem
        · subst b
          by_contra! hlt
          exact h ⟨lt_of_le_of_lt hz hlt, le_of_lt hlt⟩
        · exact ih (some b) hmem

theorem keep_of_no_positive (f : A → ℝ) (xs : List A)
    (h : ∀ a ∈ xs, f a ≤ 0) : choose f xs = none := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    have ha := h a (List.mem_cons_self ..)
    simpa [choose, not_lt.mpr ha] using ih (fun b hb => h b (List.mem_cons_of_mem a hb))

theorem keep_iff_no_positive (f : A → ℝ) (xs : List A) :
    choose f xs = none ↔ ∀ a ∈ xs, f a ≤ 0 := by
  constructor
  · intro held a ha
    have best := choice_maximizes f xs (some a) ha
    simpa [held, value] using best
  · exact keep_of_no_positive f xs

/-- When the first proposal attains a positive maximum, an equally scored
later proposal cannot displace it. -/
theorem first_positive_maximum (f : A → ℝ) (a : A) (xs : List A)
    (pos : 0 < f a) (top : ∀ b ∈ xs, f b ≤ f a) : choose f (a :: xs) = some a := by
  have bound : value f (choose f xs) ≤ f a := by
    have mem := choice_available f xs
    cases h : choose f xs with
    | none => exact le_of_lt pos
    | some b => rw [h] at mem; exact top b mem
  simp [choose, pos, bound]

/-- True and predicted gains need only agree uniformly on this decision's own
available alternatives. Compare the best action in this list with the action
actually chosen, including the possibility that either is identity. -/
theorem shortlist_regret_bound (g pred : A → ℝ) (xs : List A) (ε : ℝ) (hε : 0 ≤ ε)
    (herr : ∀ a ∈ xs, |pred a - g a| ≤ ε) :
    0 ≤ value g (choose g xs) - value g (choose pred xs) ∧
    value g (choose g xs) - value g (choose pred xs) ≤ 2 * ε := by
  have close : ∀ b, available xs b → |value pred b - value g b| ≤ ε := by
    intro b hb
    cases b with
    | none => simpa [value] using hε
    | some a => exact herr a hb
  have oracle := choice_available g xs
  have learned := choice_available pred xs
  have ho := (abs_le.mp (close _ oracle)).1
  have hl := (abs_le.mp (close _ learned)).2
  have top := choice_maximizes pred xs (choose g xs) oracle
  exact ⟨sub_nonneg.mpr (choice_maximizes g xs (choose pred xs) learned), by linarith⟩

/-- When the true gains are nonpositive and the policy keeps the original, it
matches the available oracle and its gain and regret are both zero. -/
theorem nonpositive_keep_zero_regret (g pred : A → ℝ) (xs : List A)
    (h : ∀ a ∈ xs, g a ≤ 0) (kept : choose pred xs = none) :
    value g (choose pred xs) = 0 ∧
    value g (choose g xs) - value g (choose pred xs) = 0 := by
  simp [kept, keep_of_no_positive g xs h, value]

/-- The same bound in expectation when each observable context has its own
shortlist and conditional law of references. -/
theorem expected_policy_regret {X : Type*} [Fintype X] (pages : Law X)
    (refs : X → Law Ω) (accept : X → Ω → Option A → Bool)
    (xs : X → List A) (pred : X → A → ℝ) (ε : ℝ) (hε : 0 ≤ ε)
    (herr : ∀ x a, a ∈ xs x →
      |pred x a - conditionalGain (refs x) (accept x) (some a)| ≤ ε) :
    let g := fun x a => conditionalGain (refs x) (accept x) (some a)
    (∑ x, pages.weight x * (conditionalGain (refs x) (accept x) (choose (g x) (xs x)) -
      conditionalGain (refs x) (accept x) (choose (pred x) (xs x)))) ≤ 2 * ε := by
  dsimp only
  calc
    _ ≤ ∑ x, pages.weight x * (2 * ε) := by
      apply Finset.sum_le_sum
      intro x _
      apply mul_le_mul_of_nonneg_left _ (pages.nonneg x)
      have bound := (shortlist_regret_bound
        (fun a => conditionalGain (refs x) (accept x) (some a))
        (pred x) (xs x) ε hε (herr x)).2
      simpa only [value_eq_conditional_gain] using bound
    _ = 2 * ε := by rw [← Finset.sum_mul, pages.total, one_mul]

/-- A single visible context, with two possible reference outcomes. Only the
frequency of those outcomes changes between calibration and deployment. -/
noncomputable def twoOutcomes (p : ℝ) (hp : 0 ≤ p) (hp' : p ≤ 1) : Law Bool where
  weight := fun b => if b then p else 1 - p
  nonneg := by intro b; cases b <;> simp <;> linarith
  total := by simp [Fintype.sum_bool]

def acceptsEdit (ref : Bool) (action : Option Unit) : Bool :=
  if action.isSome then ref else !ref

/-- Calibration is exact and selects the edit at +1/2. With the same evidence,
candidate and reference labels, changed frequencies yield -1/2 for that action
and make keeping optimal. -/
theorem reference_shift_reverses_edit :
    let cal := conditionalGain (twoOutcomes (3/4) (by norm_num) (by norm_num)) acceptsEdit
    let dep := conditionalGain (twoOutcomes (1/4) (by norm_num) (by norm_num)) acceptsEdit
    let selected := choose (fun a => cal (some a)) [()]
    selected = some () ∧ cal selected = 1/2 ∧ dep selected = -(1/2) ∧
      choose (fun a => dep (some a)) [()] = none := by
  norm_num [choose, value, conditionalGain, twoOutcomes, acceptsEdit, credit, Fintype.sum_bool]

end IlmTheory.EditUtility
