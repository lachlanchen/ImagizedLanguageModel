import IlmTheory.Binding

/-!
# From a paired score to a freely written reply

`IlmTheory.Binding` splits the likelihood of a right reply into a coverage part (the mass on the reply
and its exchanged twin together) and a binding part (the share of the right one inside the pair). The
paired score measures the second. This file states what that does and does not say of a reply the writer
produces by itself.

1. **The paired preference alone says nothing** (`preference_without_coverage`,
   `paired_preference_free_failure`). On two pages the writer can prefer each page's own reply to the
   other's as surely as wanted while a third reply, supported by neither page, is the most probable on
   both and both right replies together have less than any given mass.
2. **A sampled reply** is right with probability coverage times preference, and a high probability needs
   both high (`free_is_coverage_times_preference`, `free_needs_both`).
3. **A reply written by taking the most probable step** (`path`, `Greedy`). It is the reference reply
   exactly when the reference step leads at every prefix (`greedy_follows_margin`,
   `greedy_needs_weak_margin`). A complete likelihood above one half is enough (`majority_leads`,
   `greedy_writes_majority`), and so is a sum of step deficits below one half
   (`prob_ge_one_sub_deficit`, `greedy_writes_small_deficit`): both are read from the reference prefix
   without free generation.
4. **Routes that write the same surface** (`pooled`). Pooled masses are a distribution (`pooled_sum`);
   a surface can hold most of the mass while its largest route is smaller than a competitor
   (`alias_split_loses_greedy`), so the step must be chosen among surfaces after pooling. At a position
   where the two pages differ, the right word leads every third surface when twice its mass plus the
   mass of the exchanged word exceeds one, and need not otherwise (`witness_leads_of_coverage`,
   `third_can_outrank`).
5. **A teacher's systematic error** (`fitted_writer_keeps_error`, `imitator_prefers_teacher`). A writer
   that matches the teacher keeps its errors, and a likelihood fitted to the teacher prefers the
   teacher's wrong target to any correction. A judge whose errors are independent of the teacher's
   identifies the teacher's error rate from how often the two disagree
   (`teacher_error_from_disagreement`), and a clean random sample bounds it (`clean_sample_rule`).
6. **A witness for the subject** (`witness_never_hurts`, `witness_helps_iff`, `witness_resolves_iff`,
   `uninformative_witness_adds_nothing`).
   Seeing one more thing raises the best possible score exactly when it sometimes changes the decision,
   and makes the reading certain exactly when no value of it occurs under both readings.
-/

namespace IlmTheory.Free

open Finset

/-! ## 1. The paired preference alone -/

/-- Three replies. The second has share `ε` of the first two together, so the first is preferred inside
the pair as surely as wanted; the pair together has mass below `ε`; the third reply is the most
probable. -/
theorem preference_without_coverage (ε : ℝ) (h0 : 0 < ε) (h1 : ε < 1) :
    ∃ p : Fin 3 → ℝ, (∀ i, 0 < p i) ∧ ∑ i, p i = 1 ∧ p 1 = ε * (p 0 + p 1) ∧ p 0 + p 1 < ε ∧
      p 0 < p 2 ∧ p 1 < p 2 := by
  refine ⟨![ε / 2 * (1 - ε), ε / 2 * ε, 1 - ε / 2], ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i
    fin_cases i
    · simp; nlinarith
    · simp; nlinarith
    · simp; nlinarith
  · simp [Fin.sum_univ_three]; ring
  · simp; ring
  · simp; nlinarith
  · simp; nlinarith
  · simp; nlinarith

/-- Two pages. Page `false` supports reply 0 and page `true` reply 1; reply 2 is supported by neither.
On each page the page's own reply is preferred to the other page's with share `1 - ε`, each right reply
has mass below `ε`, and reply 2 is the most probable on both pages. -/
theorem paired_preference_free_failure (ε : ℝ) (h0 : 0 < ε) (h1 : ε < 1) :
    ∃ P : Bool → Fin 3 → ℝ, (∀ s i, 0 < P s i) ∧ (∀ s, ∑ i, P s i = 1) ∧
      P false 1 = ε * (P false 0 + P false 1) ∧ P true 0 = ε * (P true 1 + P true 0) ∧
      P false 0 < ε ∧ P true 1 < ε ∧ ∀ s, P s 0 < P s 2 ∧ P s 1 < P s 2 := by
  obtain ⟨p, hpos, hsum, hpref, hcov, h02, h12⟩ := preference_without_coverage ε h0 h1
  rw [Fin.sum_univ_three] at hsum
  refine ⟨fun s => if s then ![p 1, p 0, p 2] else ![p 0, p 1, p 2], ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro s i
    cases s <;> fin_cases i <;> simp [hpos]
  · intro s
    cases s <;> simp [Fin.sum_univ_three] <;> linarith
  · simpa using hpref
  · simpa using hpref
  · have := hpos 1
    simp only [Bool.false_eq_true, ↓reduceIte, Matrix.cons_val_zero]
    linarith
  · have := hpos 1
    simp only [↓reduceIte, Matrix.cons_val_one, Matrix.head_cons]
    linarith
  · intro s
    cases s
    · simpa using ⟨h02, h12⟩
    · simpa using ⟨h12, h02⟩

/-! ## 2. A sampled reply -/

/-- The mass of the right reply is the mass of the pair times its share of the pair. -/
theorem free_is_coverage_times_preference (a b : ℝ) (h : 0 < a + b) : a = (a + b) * (a / (a + b)) := by
  field_simp

/-- A right reply with probability at least `1 - η` needs coverage at least `1 - η` and a share of the
pair at least `1 - η`. -/
theorem free_needs_both (a b η : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b ≤ 1) (h : 1 - η ≤ a) :
    1 - η ≤ a + b ∧ (1 - η) * (a + b) ≤ a := by
  refine ⟨by linarith, ?_⟩
  rcases le_total 0 (1 - η) with _ | _
  · nlinarith
  · nlinarith

/-! ## 3. A reply written by taking the most probable step -/

section Writer

variable {A : Type*}

/-- The probability of a reply from a prefix: the product of the probabilities of its steps. -/
def prob (q : List A → A → ℝ) : List A → List A → ℝ
  | _, [] => 1
  | pre, a :: y => q pre a * prob q (pre ++ [a]) y

/-- The reply a chooser writes in `T` steps from a prefix. -/
def path (ch : List A → A) : List A → ℕ → List A
  | _, 0 => []
  | pre, T + 1 => ch pre :: path ch (pre ++ [ch pre]) T

/-- A writer: at every prefix a distribution over the next step. -/
def IsWriter [Fintype A] (q : List A → A → ℝ) : Prop :=
  (∀ pre a, 0 ≤ q pre a) ∧ ∀ pre, ∑ a, q pre a = 1

/-- A chooser that takes a most probable step. -/
def Greedy (q : List A → A → ℝ) (ch : List A → A) : Prop := ∀ pre a, q pre a ≤ q pre (ch pre)

/-- The reply leads: at each of its prefixes its own step is more probable than every other. -/
def Leads (q : List A → A → ℝ) : List A → List A → Prop
  | _, [] => True
  | pre, a :: y => (∀ b, b ≠ a → q pre b < q pre a) ∧ Leads q (pre ++ [a]) y

/-- The weaker form: no step is more probable than the reply's own. -/
def WeakLeads (q : List A → A → ℝ) : List A → List A → Prop
  | _, [] => True
  | pre, a :: y => (∀ b, q pre b ≤ q pre a) ∧ WeakLeads q (pre ++ [a]) y

/-- The sum over the steps of a reply of what each step lacks of certainty. -/
def deficit (q : List A → A → ℝ) : List A → List A → ℝ
  | _, [] => 0
  | pre, a :: y => (1 - q pre a) + deficit q (pre ++ [a]) y

theorem step_le_one [Fintype A] {q : List A → A → ℝ} (hq : IsWriter q) (pre : List A) (a : A) :
    q pre a ≤ 1 := by
  rw [← hq.2 pre]
  exact Finset.single_le_sum (fun c _ => hq.1 pre c) (Finset.mem_univ a)

theorem prob_nonneg [Fintype A] {q : List A → A → ℝ} (hq : IsWriter q) :
    ∀ (y pre : List A), 0 ≤ prob q pre y := by
  intro y
  induction y with
  | nil => intro _; simp [prob]
  | cons a y ih => intro pre; exact mul_nonneg (hq.1 pre a) (ih _)

theorem prob_le_one [Fintype A] {q : List A → A → ℝ} (hq : IsWriter q) :
    ∀ (y pre : List A), prob q pre y ≤ 1 := by
  intro y
  induction y with
  | nil => intro _; simp [prob]
  | cons a y ih =>
    intro pre
    exact mul_le_one (step_le_one hq pre a) (prob_nonneg hq y _) (ih _)

/-- In a distribution a member with more than half the mass is above every other. -/
theorem minority_lt {Y : Type*} [Fintype Y] [DecidableEq Y] (M : Y → ℝ) (h0 : ∀ y, 0 ≤ M y)
    (h1 : ∑ y, M y = 1) (t g : Y) (hg : g ≠ t) (h : 1 / 2 < M t) : M g < M t := by
  have : M t + M g ≤ ∑ y, M y := by
    have := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ {t, g}) (fun c _ _ => h0 c)
    rwa [Finset.sum_pair hg.symm] at this
  linarith

/-- A reply with more than half of the mass leads at every one of its prefixes. -/
theorem majority_leads [Fintype A] [DecidableEq A] {q : List A → A → ℝ} (hq : IsWriter q) :
    ∀ (y pre : List A), 1 / 2 < prob q pre y → Leads q pre y := by
  intro y
  induction y with
  | nil => intro pre _; trivial
  | cons a y ih =>
    intro pre h
    simp only [prob] at h
    have hy1 := prob_le_one hq y (pre ++ [a])
    have hy0 := prob_nonneg hq y (pre ++ [a])
    have ha0 := hq.1 pre a
    have ha1 := step_le_one hq pre a
    have hA : 1 / 2 < q pre a := lt_of_lt_of_le h (mul_le_of_le_one_right ha0 hy1)
    have hY : 1 / 2 < prob q (pre ++ [a]) y := lt_of_lt_of_le h (mul_le_of_le_one_left hy0 ha1)
    exact ⟨fun b hb => minority_lt (q pre) (hq.1 pre) (hq.2 pre) a b hb hA, ih _ hY⟩

/-- A reply that leads is the reply every most-probable-step chooser writes. -/
theorem greedy_follows_margin {q : List A → A → ℝ} (ch : List A → A) (hch : Greedy q ch) :
    ∀ (y pre : List A), Leads q pre y → path ch pre y.length = y := by
  intro y
  induction y with
  | nil => intro pre _; rfl
  | cons a y ih =>
    intro pre h
    obtain ⟨h1, h2⟩ := h
    have hc : ch pre = a := by
      by_contra hne
      exact absurd (hch pre a) (not_le.mpr (h1 _ hne))
    simp only [List.length_cons, path, hc, ih _ h2]

/-- Conversely, if a most-probable-step chooser writes the reply, no step was more probable than the
reply's own at any of its prefixes. -/
theorem greedy_needs_weak_margin {q : List A → A → ℝ} (ch : List A → A) (hch : Greedy q ch) :
    ∀ (y pre : List A), path ch pre y.length = y → WeakLeads q pre y := by
  intro y
  induction y with
  | nil => intro pre _; trivial
  | cons a y ih =>
    intro pre h
    simp only [List.length_cons, path, List.cons.injEq] at h
    obtain ⟨hc, hrest⟩ := h
    rw [hc] at hrest
    exact ⟨fun b => hc ▸ hch pre b, ih _ hrest⟩

/-- A complete likelihood above one half (a cost below one bit for the whole reply) is enough: the
writer writes that reply. -/
theorem greedy_writes_majority [Fintype A] [DecidableEq A] {q : List A → A → ℝ} (hq : IsWriter q)
    (ch : List A → A) (hch : Greedy q ch) (y pre : List A) (h : 1 / 2 < prob q pre y) :
    path ch pre y.length = y :=
  greedy_follows_margin ch hch y pre (majority_leads hq y pre h)

theorem deficit_nonneg [Fintype A] {q : List A → A → ℝ} (hq : IsWriter q) :
    ∀ (y pre : List A), 0 ≤ deficit q pre y := by
  intro y
  induction y with
  | nil => intro _; simp [deficit]
  | cons a y ih =>
    intro pre
    have := step_le_one hq pre a
    have := ih (pre ++ [a])
    simp only [deficit]
    linarith

/-- The probability of a reply is at least one minus the sum of its step deficits. -/
theorem prob_ge_one_sub_deficit [Fintype A] {q : List A → A → ℝ} (hq : IsWriter q) :
    ∀ (y pre : List A), 1 - deficit q pre y ≤ prob q pre y := by
  intro y
  induction y with
  | nil => intro _; simp [deficit, prob]
  | cons a y ih =>
    intro pre
    have ha0 := hq.1 pre a
    have ha1 := step_le_one hq pre a
    have hD := deficit_nonneg hq y (pre ++ [a])
    have hI := ih (pre ++ [a])
    simp only [deficit, prob]
    nlinarith [mul_le_mul_of_nonneg_left hI ha0, mul_nonneg (sub_nonneg.mpr ha1) hD]

/-- Step deficits along the reference that sum to less than one half: the writer writes the reference. -/
theorem greedy_writes_small_deficit [Fintype A] [DecidableEq A] {q : List A → A → ℝ} (hq : IsWriter q)
    (ch : List A → A) (hch : Greedy q ch) (y pre : List A) (h : deficit q pre y < 1 / 2) :
    path ch pre y.length = y := by
  apply greedy_writes_majority hq ch hch
  have := prob_ge_one_sub_deficit hq y pre
  linarith

end Writer

/-! ## 4. Routes that write the same surface -/

section Pooled

variable {A W : Type*} [Fintype A] [DecidableEq W]

/-- The mass of a surface: the sum over the routes that write it. -/
def pooled (surf : A → W) (q : A → ℝ) (w : W) : ℝ := ∑ a in univ.filter (fun a => surf a = w), q a

theorem pooled_nonneg (surf : A → W) (q : A → ℝ) (h : ∀ a, 0 ≤ q a) (w : W) : 0 ≤ pooled surf q w :=
  Finset.sum_nonneg fun a _ => h a

/-- Pooled masses sum to what the routes sum to: the surfaces are a distribution when the routes are. -/
theorem pooled_sum [Fintype W] (surf : A → W) (q : A → ℝ) : ∑ w, pooled surf q w = ∑ a, q a :=
  Finset.sum_fiberwise univ surf q

/-- No route of a surface has more mass than the surface. -/
theorem route_le_pooled (surf : A → W) (q : A → ℝ) (h : ∀ a, 0 ≤ q a) (a : A) :
    q a ≤ pooled surf q (surf a) :=
  Finset.single_le_sum (fun c _ => h c) (by simp)

end Pooled

/-- Two routes write the reference surface and hold most of the mass together; a competitor's single
route is larger than either. A chooser among routes leaves the reference; a chooser among pooled
surfaces keeps it. -/
theorem alias_split_loses_greedy :
    ∃ q : Fin 3 → ℝ, (∀ i, 0 ≤ q i) ∧ ∑ i, q i = 1 ∧ 1 / 2 < q 0 + q 1 ∧ q 0 < q 2 ∧ q 1 < q 2 := by
  refine ⟨![3 / 10, 3 / 10, 4 / 10], ?_, ?_, ?_, ?_, ?_⟩
  · intro i; fin_cases i <;> simp <;> norm_num
  · simp [Fin.sum_univ_three]; norm_num
  · simp; norm_num
  · simp; norm_num
  · simp; norm_num

/-- At a position where the two pages differ: `p` the pooled mass of the page's own word, `p'` that of
the exchanged word, `z` that of any third surface. If the preference is right and twice `p` plus `p'`
exceeds one, the page's own word leads every surface. -/
theorem witness_leads_of_coverage (p p' z : ℝ) (hz : z ≤ 1 - p - p') (hpref : p' < p)
    (hcov : 1 < 2 * p + p') : z < p ∧ p' < p :=
  ⟨by linarith, hpref⟩

/-- Otherwise the rest of the mass, on one third surface, is at least as large: a right preference does
not make the word lead. -/
theorem third_can_outrank (p p' : ℝ) (h : 2 * p + p' ≤ 1) : p ≤ 1 - p - p' := by linarith

/-! ## 5. A teacher's systematic error -/

/-- A writer that matches the teacher on a source is wrong there whenever the teacher is. -/
theorem fitted_writer_keeps_error {S Y : Type*} (Good : S → Y → Prop) (R Wr : S → Y)
    (h : ∀ s, Wr s = R s) (s : S) (hs : ¬ Good s (R s)) : ¬ Good s (Wr s) := by
  rw [h]; exact hs

/-- A likelihood that has learned the teacher (more than half of its mass on the teacher's target)
prefers the teacher's target to every other reply, a corrected one included. -/
theorem imitator_prefers_teacher {Y : Type*} [Fintype Y] [DecidableEq Y] (M : Y → ℝ) (h0 : ∀ y, 0 ≤ M y)
    (h1 : ∑ y, M y = 1) (teacher corrected : Y) (hne : corrected ≠ teacher) (h : 1 / 2 < M teacher) :
    M corrected < M teacher :=
  minority_lt M h0 h1 teacher corrected hne h

/-- A judge that errs with rate `j`, independently of the teacher's errors of rate `e`, disagrees with
the teacher at rate `d = e (1 - j) + j (1 - e)`. Unless the judge is a coin, the teacher's rate is read
from the disagreement. -/
theorem teacher_error_from_disagreement (e j d : ℝ) (hd : d = e * (1 - j) + j * (1 - e))
    (hj : j ≠ 1 / 2) : e = (d - j) / (1 - 2 * j) := by
  have h : (1 - 2 * j) ≠ 0 := by
    intro h0
    apply hj
    linarith
  rw [eq_div_iff h, hd]
  ring

/-- A judge that does not err disagrees exactly as often as the teacher errs. -/
theorem sure_judge_disagreement (e d : ℝ) (hd : d = e * (1 - 0) + 0 * (1 - e)) : d = e := by
  rw [hd]; ring

/-- Three over `n`: if the rate of errors were at least `3 / n`, a random sample of `n` targets would
show none with chance below one in twenty. -/
theorem clean_sample_rule (n : ℕ) (ε : ℝ) (h1 : ε ≤ 1) (hn : 3 ≤ ε * n) : (1 - ε) ^ n < 1 / 20 := by
  have h := Binding.all_pass_chance_le h1 n
  have h3 : Real.exp (-(ε * n)) ≤ Real.exp (-3) := Real.exp_le_exp.mpr (by linarith)
  have he : Real.exp 3 = Real.exp 1 ^ 3 := by
    rw [← Real.exp_nat_mul]; norm_num
  have h20 : (20 : ℝ) < Real.exp 3 := by
    rw [he]
    have := Real.exp_one_gt_d9
    have h27 : (2.7182818283 : ℝ) ^ 3 < Real.exp 1 ^ 3 := pow_lt_pow_left this (by norm_num) (by norm_num)
    have : (20 : ℝ) < (2.7182818283 : ℝ) ^ 3 := by norm_num
    linarith
  have hneg : Real.exp (-3) < 1 / 20 := by
    rw [Real.exp_neg, inv_eq_one_div]
    exact one_div_lt_one_div_of_lt (by norm_num) h20
  linarith

/-! ## 6. A witness for the subject -/

section Witness

variable {V : Type*} [Fintype V]

/-- Two readings of a page; `a v` and `b v` are the masses of each reading together with value `v` of a
further thing seen. Seeing it never lowers the best possible score. -/
theorem witness_never_hurts (a b : V → ℝ) : max (∑ v, a v) (∑ v, b v) ≤ ∑ v, max (a v) (b v) :=
  max_le (Finset.sum_le_sum fun _ _ => le_max_left _ _) (Finset.sum_le_sum fun _ _ => le_max_right _ _)

/-- It raises the best possible score exactly when it sometimes changes the decision: some value under
which the first reading is the more probable and some value under which the second is. -/
theorem witness_helps_iff (a b : V → ℝ) :
    max (∑ v, a v) (∑ v, b v) < ∑ v, max (a v) (b v) ↔ (∃ v, a v < b v) ∧ ∃ v, b v < a v := by
  constructor
  · intro h
    by_contra hcon
    rw [not_and_or] at hcon
    rcases hcon with h1 | h2
    · push_neg at h1
      have : ∑ v, max (a v) (b v) = ∑ v, a v := Finset.sum_congr rfl fun v _ => max_eq_left (h1 v)
      rw [this] at h
      exact absurd (le_max_left _ _) (not_le.mpr h)
    · push_neg at h2
      have : ∑ v, max (a v) (b v) = ∑ v, b v := Finset.sum_congr rfl fun v _ => max_eq_right (h2 v)
      rw [this] at h
      exact absurd (le_max_right _ _) (not_le.mpr h)
  · rintro ⟨⟨v1, h1⟩, ⟨v2, h2⟩⟩
    apply max_lt
    · exact Finset.sum_lt_sum (fun v _ => le_max_left _ _) ⟨v1, Finset.mem_univ _, lt_max_of_lt_right h1⟩
    · exact Finset.sum_lt_sum (fun v _ => le_max_right _ _) ⟨v2, Finset.mem_univ _, lt_max_of_lt_left h2⟩

/-- It makes the reading certain exactly when no value occurs under both readings. -/
theorem witness_resolves_iff (a b : V → ℝ) (ha : ∀ v, 0 ≤ a v) (hb : ∀ v, 0 ≤ b v) :
    ∑ v, max (a v) (b v) = ∑ v, a v + ∑ v, b v ↔ ∀ v, a v = 0 ∨ b v = 0 := by
  rw [← Finset.sum_add_distrib]
  have hle : ∀ v ∈ (univ : Finset V), max (a v) (b v) ≤ a v + b v := fun v _ =>
    max_le (by linarith [hb v]) (by linarith [ha v])
  rw [Finset.sum_eq_sum_iff_of_le hle]
  constructor
  · intro h v
    have := h v (Finset.mem_univ v)
    rcases le_total (a v) (b v) with hab | hab
    · left
      rw [max_eq_right hab] at this
      linarith
    · right
      rw [max_eq_left hab] at this
      linarith
  · intro h v _
    rcases h v with h0 | h0
    · rw [h0, zero_add]; exact max_eq_right (hb v)
    · rw [h0, add_zero]; exact max_eq_left (ha v)

/-- A thing seen whose value says nothing of the reading (the same share of each value's mass belongs to
the first reading) adds nothing to the best possible score. -/
theorem uninformative_witness_adds_nothing (a b : V → ℝ) (c : ℝ) (hc : ∀ v, a v = c * (a v + b v))
    (hpos : ∀ v, 0 ≤ a v + b v) :
    ∑ v, max (a v) (b v) = max (∑ v, a v) (∑ v, b v) := by
  have hb : ∀ v, b v = (1 - c) * (a v + b v) := fun v => by linarith [hc v]
  rcases le_total c (1 - c) with hle | hle
  · have h2 : ∀ v, a v ≤ b v := fun v => by
      have := mul_le_mul_of_nonneg_right hle (hpos v)
      linarith [hc v, hb v]
    rw [max_eq_right (Finset.sum_le_sum fun v _ => h2 v)]
    exact Finset.sum_congr rfl fun v _ => max_eq_right (h2 v)
  · have h2 : ∀ v, b v ≤ a v := fun v => by
      have := mul_le_mul_of_nonneg_right hle (hpos v)
      linarith [hc v, hb v]
    rw [max_eq_left (Finset.sum_le_sum fun v _ => h2 v)]
    exact Finset.sum_congr rfl fun v _ => max_eq_left (h2 v)

end Witness

end IlmTheory.Free
