import Mathlib

/-!
# Signs as operators on a meaning image

The count system keeps a table for every context it has met; the field of meaning images
(`IlmTheory.Field`) adds the images of the signs read and lets them fade. This file states what lies
between and around the two.

* **The picture of what can follow** (`futures`). Two contexts are alike exactly when the same
  continuations get the same values after both. That picture is a sufficient state, every sufficient
  state refines it, and a machine with fewer states than there are distinct pictures cannot be right
  (`futures_sufficient`, `sufficient_refines_futures`, `states_ge_futures`).
* **Signs as operators** (`op`, `value`). A sign acts on a vector of `n` numbers by a matrix; a string
  acts by the product. The table of the language over chosen contexts and continuations factors through
  the `n` numbers, so its rank is at most `n` (`hankel_factors`, `hankel_rank_le`): no operator model has
  fewer numbers in its state than that rank. The operators are recovered from such tables by one
  factorisation, with no descent (`spectral_recovery`), and they are fixed only up to an invertible
  change of the numbers (`value_change_of_basis`).
* **Counting is the case of one-hot images** (`table_is_operator_model`), and a state can carry what no
  window carries (`flag_not_windowed`, `flag_two_states`).
* **Superposition is the commuting case** (`op_perm_of_commute`, `noncommuting_carry_order`). A field
  read by a linear unit is a sum of terms, one for each past sign, and such a sum cannot tell whether two
  past signs agree (`additive_cannot_read_agreement`). Conversely a score over collections of past signs in
  which adding a sign always changes it by the same amount is exactly a linear reading of the superposed
  image (`no_interaction_iff_sum`, `no_interaction_iff_reading_of_superposed`): where signs do not
  interact, the superposition of their images holds all that they say.
* **A keep for every sign** (`gated`). The field `f ← g x * f + v x` multiplies the past by the keeps
  of everything read since (`gated_append`); equal keeps give back the fading sum, keeps of one the plain
  sum in any order (`gated_keeps_one`, `gated_keeps_one_perm`); a keep of zero closes what came before
  (`gate_zero_closes`); signs that keep everything and add nothing are passed over, at any distance
  (`gated_skips_neutral`); and `d` kept numbers read any table between an earlier and a later sign whose
  rank is at most `d` (`gates_read_interaction`, `gates_read_any_pair_table`), agreement among them
  (`gates_read_agreement`). The gated field is itself an operator model of `n + 1` numbers
  (`gated_is_operator_model`).
-/

namespace IlmTheory.Operators

open Matrix

/-! ## The picture of what can follow -/

section Futures

variable {σ R Q : Type*}

/-- The picture of what can follow a context: for every continuation, the value of the whole. -/
def futures (f : List σ → R) (u : List σ) : List σ → R := fun v => f (u ++ v)

/-- A state is sufficient when the state reached and the continuation determine the value. -/
def Sufficient (f : List σ → R) (s : List σ → Q) : Prop :=
  ∃ F : Q → List σ → R, ∀ u v, f (u ++ v) = F (s u) v

/-- The picture of what can follow is a sufficient state. -/
theorem futures_sufficient (f : List σ → R) : Sufficient f (futures f) :=
  ⟨fun q v => q v, fun _ _ => rfl⟩

/-- Every sufficient state refines it: contexts that reach the same state have the same futures. -/
theorem sufficient_refines_futures (f : List σ → R) (s : List σ → Q) (hs : Sufficient f s) {u u' : List σ}
    (h : s u = s u') : futures f u = futures f u' := by
  obtain ⟨F, hF⟩ := hs
  funext v
  simp only [futures, hF, h]

/-- The picture after further signs is read off the picture before them. -/
theorem futures_append (f : List σ → R) (u w : List σ) :
    futures f (u ++ w) = fun v => futures f u (w ++ v) := by
  funext v
  simp [futures, List.append_assoc]

/-- Contexts that are alike stay alike whatever is read next. -/
theorem alike_stay_alike (f : List σ → R) {u u' : List σ} (h : futures f u = futures f u') (w : List σ) :
    futures f (u ++ w) = futures f (u' ++ w) := by
  rw [futures_append, futures_append, h]

/-- A sufficient machine has at least as many states as there are distinct pictures of the future. -/
theorem states_ge_futures [Fintype Q] (f : List σ → R) (s : List σ → Q) (hs : Sufficient f s)
    (C : Finset (List σ)) (hC : Set.InjOn (futures f) C) : C.card ≤ Fintype.card Q := by
  classical
  have hinj : Set.InjOn s C := fun u hu u' hu' h => hC hu hu' (sufficient_refines_futures f s hs h)
  calc C.card = (C.image s).card := (Finset.card_image_of_injOn hinj).symm
    _ ≤ Fintype.card Q := Finset.card_le_univ _

end Futures

/-! ## Signs as operators -/

section Model

variable {σ : Type*} {n : Type*} [Fintype n] [DecidableEq n]

/-- The operator of a string: the product of the operators of its signs, in the order read. -/
def op (A : σ → Matrix n n ℝ) : List σ → Matrix n n ℝ
  | [] => 1
  | x :: w => A x * op A w

/-- The value of a string: the opening image carried through the operators and read by the closing one. -/
def value (α : n → ℝ) (A : σ → Matrix n n ℝ) (β : n → ℝ) (w : List σ) : ℝ :=
  α ⬝ᵥ (op A w *ᵥ β)

/-- The operator of two strings read one after the other is the product of their operators. -/
theorem op_append (A : σ → Matrix n n ℝ) (u v : List σ) : op A (u ++ v) = op A u * op A v := by
  induction u with
  | nil => simp [op]
  | cons x u ih => simp [op, ih, Matrix.mul_assoc]

/-- The futures of a context are a linear reading of the image the context has made. -/
theorem futures_linear (α : n → ℝ) (A : σ → Matrix n n ℝ) (β : n → ℝ) (u v : List σ) :
    futures (value α A β) u v = (α ᵥ* op A u) ⬝ᵥ (op A v *ᵥ β) := by
  simp only [futures, value, op_append]
  rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec]

/-- Contexts that make the same image have the same futures. -/
theorem same_image_same_futures (α : n → ℝ) (A : σ → Matrix n n ℝ) (β : n → ℝ) {u u' : List σ}
    (h : α ᵥ* op A u = α ᵥ* op A u') : futures (value α A β) u = futures (value α A β) u' := by
  funext v
  rw [futures_linear, futures_linear, h]

theorem op_change_of_basis (A : σ → Matrix n n ℝ) (M N : Matrix n n ℝ) (h : M * N = 1) (w : List σ) :
    op (fun x => N * A x * M) w = N * op A w * M := by
  have h' : N * M = 1 := Matrix.mul_eq_one_comm.mp h
  induction w with
  | nil => simp [op, h']
  | cons x w ih =>
    simp only [op, ih]
    calc N * A x * M * (N * op A w * M) = N * A x * (M * N) * op A w * M := by
          simp only [Matrix.mul_assoc]
      _ = N * (A x * op A w) * M := by rw [h]; simp only [Matrix.mul_one, Matrix.mul_assoc]

/-- The numbers of the image are fixed only up to an invertible change: the changed model says the same
of every string. -/
theorem value_change_of_basis (α : n → ℝ) (A : σ → Matrix n n ℝ) (β : n → ℝ) (M N : Matrix n n ℝ)
    (h : M * N = 1) (w : List σ) :
    value (α ᵥ* M) (fun x => N * A x * M) (N *ᵥ β) w = value α A β w := by
  simp only [value, op_change_of_basis A M N h]
  rw [Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_vecMul, Matrix.dotProduct_mulVec]
  have : M * (N * op A w * M * N) = op A w := by
    calc M * (N * op A w * M * N) = (M * N) * op A w * (M * N) := by simp only [Matrix.mul_assoc]
      _ = op A w := by rw [h]; simp
  rw [this]

/-- Operators that commute give the same product in any order: the order of the signs is not kept. -/
theorem op_perm_of_commute (A : σ → Matrix n n ℝ) (hc : ∀ x y, A x * A y = A y * A x) {w w' : List σ}
    (h : w.Perm w') : op A w = op A w' := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [op, ih]
  | swap x y l => simp only [op]; rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, hc y x]
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

/-- Operators that do not commute keep the order: two signs whose two orders get different values. -/
theorem noncommuting_carry_order :
    ∃ (α : Fin 2 → ℝ) (A : Bool → Matrix (Fin 2) (Fin 2) ℝ) (β : Fin 2 → ℝ),
      value α A β [true, false] ≠ value α A β [false, true] := by
  refine ⟨![1, 0], fun b => if b then !![1, 1; 0, 1] else !![0, 0; 0, 1], ![0, 1], ?_⟩
  simp [value, op, Matrix.mulVec, dotProduct, Fin.sum_univ_two, Matrix.mul_apply]

end Model

/-! ## The table of a language over contexts and continuations -/

section Hankel

variable {σ : Type*} {n : Type*} [Fintype n] [DecidableEq n]
variable {P S : Type*} [Fintype P] [Fintype S]

/-- The table of a language: a row for each chosen context, a column for each chosen continuation. -/
def hankel (f : List σ → ℝ) (p : P → List σ) (s : S → List σ) : Matrix P S ℝ :=
  Matrix.of fun i j => f (p i ++ s j)

/-- The same table with one sign read between the context and the continuation. -/
def hankelAt (f : List σ → ℝ) (x : σ) (p : P → List σ) (s : S → List σ) : Matrix P S ℝ :=
  Matrix.of fun i j => f (p i ++ x :: s j)

/-- The images the chosen contexts make. -/
def forward (α : n → ℝ) (A : σ → Matrix n n ℝ) (p : P → List σ) : Matrix P n ℝ :=
  Matrix.of fun i k => (α ᵥ* op A (p i)) k

/-- How each number of the image is read by the chosen continuations. -/
def backward (A : σ → Matrix n n ℝ) (β : n → ℝ) (s : S → List σ) : Matrix n S ℝ :=
  Matrix.of fun k j => (op A (s j) *ᵥ β) k

omit [Fintype P] [Fintype S] in
/-- The table factors through the image. -/
theorem hankel_factors (α : n → ℝ) (A : σ → Matrix n n ℝ) (β : n → ℝ) (p : P → List σ) (s : S → List σ) :
    hankel (value α A β) p s = forward α A p * backward A β s := by
  ext i j
  simp only [hankel, forward, backward, Matrix.of_apply, Matrix.mul_apply, value, op_append]
  rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec]
  rfl

omit [Fintype P] [Fintype S] in
/-- So does the table with a sign in between, and the sign's operator stands in the middle. -/
theorem hankelAt_factors (α : n → ℝ) (A : σ → Matrix n n ℝ) (β : n → ℝ) (x : σ) (p : P → List σ)
    (s : S → List σ) : hankelAt (value α A β) x p s = forward α A p * A x * backward A β s := by
  ext i j
  simp only [hankelAt, Matrix.of_apply, value, op_append, op]
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.dotProduct_mulVec]
  simp only [Matrix.mul_apply, forward, backward, Matrix.of_apply, dotProduct, Matrix.vecMul]

omit [Fintype P] in
/-- The rank of the table is at most the number of numbers in the image: no operator model of a
language has a smaller image than the rank of any of its tables. -/
theorem hankel_rank_le (α : n → ℝ) (A : σ → Matrix n n ℝ) (β : n → ℝ) (p : P → List σ) (s : S → List σ) :
    (hankel (value α A β) p s).rank ≤ Fintype.card n := by
  rw [hankel_factors]
  exact (Matrix.rank_mul_le_left _ _).trans (Matrix.rank_le_card_width _)

/-- Recovery from tables by one factorisation. Whatever `L` and `R` make `L * H * R` the identity, the
operators `L * H_x * R`, opened by the row of the empty context and closed by the column of the empty
continuation, say of every string what the language says. Only values of the language on the chosen
contexts and continuations enter. -/
theorem spectral_recovery (α : n → ℝ) (A : σ → Matrix n n ℝ) (β : n → ℝ) (p : P → List σ) (s : S → List σ)
    (L : Matrix n P ℝ) (R : Matrix S n ℝ) (h : L * hankel (value α A β) p s * R = 1) (w : List σ) :
    value ((fun j => value α A β (s j)) ᵥ* R) (fun x => L * hankelAt (value α A β) x p s * R)
        (L *ᵥ fun i => value α A β (p i)) w
      = value α A β w := by
  have hMN : (backward A β s * R) * (L * forward α A p) = 1 := by
    rw [Matrix.mul_eq_one_comm]
    rw [hankel_factors] at h
    calc L * forward α A p * (backward A β s * R) = L * (forward α A p * backward A β s) * R := by
          simp only [Matrix.mul_assoc]
      _ = 1 := h
  have h1 : (fun j => value α A β (s j)) = α ᵥ* backward A β s := by
    funext j
    simp only [value, backward, Matrix.vecMul, dotProduct, Matrix.of_apply]
  have h2 : (fun i => value α A β (p i)) = forward α A p *ᵥ β := by
    funext i
    simp only [value, forward, Matrix.mulVec, Matrix.of_apply]
    rw [Matrix.dotProduct_mulVec]
  have h3 : (fun x => L * hankelAt (value α A β) x p s * R)
      = fun x => (L * forward α A p) * A x * (backward A β s * R) := by
    funext x
    rw [hankelAt_factors]
    simp only [Matrix.mul_assoc]
  rw [h1, h2, h3, Matrix.vecMul_vecMul, Matrix.mulVec_mulVec]
  exact value_change_of_basis α A β _ _ hMN w

end Hankel

/-! ## Counting is the case of one-hot images; a state carries what no window carries -/

section Counting

variable {σ Q : Type*}

/-- A context machine: the next context is a function of the context and the sign read. -/
def run (δ : Q → σ → Q) : Q → List σ → Q
  | q, [] => q
  | q, x :: w => run δ (δ q x) w

/-- The product of the table entries met along a string. -/
def weight (δ : Q → σ → Q) (c : Q → σ → ℝ) : Q → List σ → ℝ
  | _, [] => 1
  | q, x :: w => c q x * weight δ c (δ q x) w

/-- The operator of a sign in a table: from each context to the one context that follows it. -/
def tableOp [DecidableEq Q] (δ : Q → σ → Q) (c : Q → σ → ℝ) (x : σ) : Matrix Q Q ℝ :=
  Matrix.of fun q q' => if δ q x = q' then c q x else 0

theorem tableOp_mulVec [Fintype Q] [DecidableEq Q] (δ : Q → σ → Q) (c : Q → σ → ℝ) (x : σ) (g : Q → ℝ)
    (q : Q) : (tableOp δ c x *ᵥ g) q = c q x * g (δ q x) := by
  simp [tableOp, Matrix.mulVec, dotProduct]

/-- A table of counts is an operator model whose images are one-hot: one number for each context. -/
theorem table_is_operator_model [Fintype Q] [DecidableEq Q] (δ : Q → σ → Q) (c : Q → σ → ℝ) (q₀ : Q)
    (w : List σ) : value (Pi.single q₀ 1) (tableOp δ c) (fun _ => 1) w = weight δ c q₀ w := by
  have key : ∀ (w : List σ) (q : Q), (op (tableOp δ c) w *ᵥ fun _ => (1 : ℝ)) q = weight δ c q w := by
    intro w
    induction w with
    | nil => intro q; simp [op, weight]
    | cons x w ih =>
      intro q
      simp only [op, weight]
      rw [← Matrix.mulVec_mulVec, tableOp_mulVec, ih]
  simp [value, key]

/-- A function reads a window of `k` signs when the last `k` signs determine it. -/
def Windowed {R : Type*} (k : ℕ) (g : List σ → R) : Prop :=
  ∀ u u' v : List σ, v.length = k → g (u ++ v) = g (u' ++ v)

/-- Whether a given sign has been read is not determined by any window. -/
theorem flag_not_windowed [DecidableEq σ] (a b : σ) (hab : a ≠ b) (k : ℕ) :
    ¬ Windowed k (fun w : List σ => decide (a ∈ w)) := by
  intro h
  have := h [a] [] (List.replicate k b) (by simp)
  simp [List.mem_replicate, hab] at this

/-- A machine of two states carries it over any distance. -/
theorem flag_two_states [DecidableEq σ] (a : σ) (w : List σ) :
    run (fun (q : Bool) (x : σ) => q || decide (x = a)) false w = decide (a ∈ w) := by
  have key : ∀ (w : List σ) (q : Bool),
      run (fun (q : Bool) (x : σ) => q || decide (x = a)) q w = (q || decide (a ∈ w)) := by
    intro w
    induction w with
    | nil => intro q; simp [run]
    | cons x w ih =>
      intro q
      simp only [run, ih, List.mem_cons]
      by_cases hx : x = a
      · subst hx; simp
      · have : ¬ a = x := fun h => hx h.symm
        simp [hx, this]
  simpa using key w false

end Counting

/-! ## What a sum over past signs cannot say -/

section Additive

variable {σ : Type*}

/-- A score that is a sum of a term for each of two past signs gives the two agreeing histories the same
total as the two disagreeing ones. -/
theorem additive_exchange (s t : σ → ℝ) (a b : σ) :
    (s a + t a) + (s b + t b) = (s a + t b) + (s b + t a) := by ring

/-- So it cannot be above a threshold on both agreeing histories and at or below it on both disagreeing
ones: whether two past signs agree is not read by a sum. -/
theorem additive_cannot_read_agreement (s t : σ → ℝ) (a b : σ) (θ : ℝ) :
    ¬ (θ < s a + t a ∧ θ < s b + t b ∧ s a + t b ≤ θ ∧ s b + t a ≤ θ) := by
  rintro ⟨h1, h2, h3, h4⟩
  linarith [additive_exchange s t a b]

/-- A score over collections of past signs has no interaction when adding a sign changes it by the same
amount whatever else is there. -/
def NoInteraction {ι : Type*} (F : Multiset ι → ℝ) : Prop :=
  ∀ (h : Multiset ι) (a b : ι), F (a ::ₘ b ::ₘ h) - F (b ::ₘ h) = F (a ::ₘ h) - F h

/-- A score has no interaction exactly when it is a constant plus a term for each sign present. -/
theorem no_interaction_iff_sum {ι : Type*} (F : Multiset ι → ℝ) :
    NoInteraction F ↔ ∃ (c : ℝ) (w : ι → ℝ), ∀ h, F h = c + (h.map w).sum := by
  constructor
  · intro hF
    have step : ∀ (h : Multiset ι) (a : ι), F (a ::ₘ h) - F h = F {a} - F 0 := by
      intro h a
      induction h using Multiset.induction with
      | empty => rfl
      | cons b h ih => rw [hF h a b, ih]
    refine ⟨F 0, fun a => F {a} - F 0, fun h => ?_⟩
    induction h using Multiset.induction with
    | empty => simp
    | cons a h ih =>
      rw [Multiset.map_cons, Multiset.sum_cons]
      linarith [step h a]
  · rintro ⟨c, w, hF⟩ h a b
    simp only [hF, Multiset.map_cons, Multiset.sum_cons]
    ring

/-- The superposed image of a collection of signs: how many times each sign is in it. -/
def superposed {ι : Type*} [DecidableEq ι] (h : Multiset ι) : ι → ℝ := fun i => (h.count i : ℝ)

/-- A sum of a term for each sign present is a linear reading of the superposed image. -/
theorem sum_is_reading_of_superposed {ι : Type*} [Fintype ι] [DecidableEq ι] (w : ι → ℝ) (h : Multiset ι) :
    (h.map w).sum = w ⬝ᵥ superposed h := by
  rw [Finset.sum_multiset_map_count]
  simp only [dotProduct, superposed, nsmul_eq_mul]
  rw [Finset.sum_subset (Finset.subset_univ h.toFinset)]
  · exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  · intro i _ hi
    have : h.count i = 0 := Multiset.count_eq_zero.mpr (by simpa using hi)
    simp [this]

/-- So a score without interaction is exactly a constant plus a linear reading of the superposed image:
where signs do not interact, the superposition of their images holds all that they say. -/
theorem no_interaction_iff_reading_of_superposed {ι : Type*} [Fintype ι] [DecidableEq ι]
    (F : Multiset ι → ℝ) :
    NoInteraction F ↔ ∃ (c : ℝ) (w : ι → ℝ), ∀ h, F h = c + w ⬝ᵥ superposed h := by
  rw [no_interaction_iff_sum]
  constructor
  · rintro ⟨c, w, hF⟩
    exact ⟨c, w, fun h => by rw [hF, sum_is_reading_of_superposed]⟩
  · rintro ⟨c, w, hF⟩
    exact ⟨c, w, fun h => by rw [hF, sum_is_reading_of_superposed]⟩

end Additive

/-! ## A keep for every sign -/

section Gated

variable {σ : Type*} {n : Type*}

/-- The field with a keep for every sign, over a history given newest sign first: the sign read
multiplies what was there by its keep, number by number, and adds its own image. -/
def gated (g v : σ → n → ℝ) : List σ → n → ℝ
  | [] => 0
  | x :: past => g x * gated g v past + v x

/-- The product of the keeps of a stretch of signs. -/
def keep (g : σ → n → ℝ) : List σ → n → ℝ
  | [] => 1
  | x :: w => g x * keep g w

/-- The past is multiplied by the keeps of everything read since. -/
theorem gated_append (g v : σ → n → ℝ) (recent past : List σ) :
    gated g v (recent ++ past) = keep g recent * gated g v past + gated g v recent := by
  induction recent with
  | nil => simp [gated, keep]
  | cons x w ih =>
    show g x * gated g v (w ++ past) + v x = keep g (x :: w) * gated g v past + gated g v (x :: w)
    rw [ih]
    simp only [gated, keep]
    ring

/-- With every keep equal to one number the field is the fading sum of `IlmTheory.Field`. -/
theorem gated_equal_keeps (l : ℝ) (v : σ → n → ℝ) (x : σ) (past : List σ) :
    gated (fun _ _ => l) v (x :: past) = l • gated (fun _ _ => l) v past + v x := by
  funext i
  simp [gated]

/-- With every keep one the field is the plain sum of the images. -/
theorem gated_keeps_one (v : σ → n → ℝ) (w : List σ) : gated (fun _ => 1) v w = (w.map v).sum := by
  induction w with
  | nil => simp [gated]
  | cons x w ih => simp [gated, ih, add_comm]

/-- So the order of the signs is not kept. -/
theorem gated_keeps_one_perm (v : σ → n → ℝ) {w w' : List σ} (h : w.Perm w') :
    gated (fun _ => 1) v w = gated (fun _ => 1) v w' := by
  rw [gated_keeps_one, gated_keeps_one]
  exact (h.map v).sum_eq

/-- A sign whose keep is zero closes what came before it. -/
theorem gate_zero_closes (g v : σ → n → ℝ) (x : σ) (hx : g x = 0) (past : List σ) :
    gated g v (x :: past) = v x := by
  simp [gated, hx]

/-- Signs that keep everything and add nothing are passed over. -/
theorem gated_skips_neutral (g v : σ → n → ℝ) (c : σ) (hg : g c = 1) (hv : v c = 0) (k : ℕ)
    (past : List σ) : gated g v (List.replicate k c ++ past) = gated g v past := by
  induction k with
  | zero => simp
  | succ k ih => simp [List.replicate_succ, gated, hg, hv, ih]

/-- Two signs in the two orders leave the same field exactly when a balance holds; otherwise the field
keeps the order. -/
theorem gated_order (g v : σ → n → ℝ) (a b : σ) :
    gated g v [b, a] = gated g v [a, b] ↔ (1 - g a) * v b = (1 - g b) * v a := by
  simp only [gated, mul_zero, zero_add]
  constructor
  · intro h
    funext i
    have := congrFun h i
    simp only [Pi.add_apply, Pi.mul_apply, Pi.sub_apply, Pi.one_apply] at this ⊢
    linarith
  · intro h
    funext i
    have := congrFun h i
    simp only [Pi.add_apply, Pi.mul_apply, Pi.sub_apply, Pi.one_apply] at this ⊢
    linarith

/-- What a linear unit reads after an earlier sign `a` and a later sign `b`: a product term between the
keep of the later sign and the image of the earlier one, and a term in the later sign alone. -/
theorem gates_read_interaction [Fintype n] (g v : σ → n → ℝ) (r : n → ℝ) (a b : σ) :
    r ⬝ᵥ gated g v [b, a] = ∑ i, r i * g b i * v a i + r ⬝ᵥ v b := by
  simp only [gated, mul_zero, zero_add, dotProduct, Pi.add_apply, Pi.mul_apply, mul_add,
    Finset.sum_add_distrib, mul_assoc]

/-- The same reading across any number of signs passed over in between. -/
theorem gates_read_interaction_at_distance [Fintype n] (g v : σ → n → ℝ) (r : n → ℝ) (a b c : σ)
    (hg : g c = 1) (hv : v c = 0) (k : ℕ) :
    r ⬝ᵥ gated g v (b :: (List.replicate k c ++ [a])) = ∑ i, r i * g b i * v a i + r ⬝ᵥ v b := by
  rw [← gates_read_interaction]
  simp only [gated, gated_skips_neutral g v c hg hv k [a]]

/-- With one kept number for each sign, any table between an earlier and a later sign is read exactly
(up to the constant one). -/
theorem gates_read_any_pair_table [Fintype σ] [DecidableEq σ] (T : σ → σ → ℝ) (a b : σ) :
    (fun _ => (1 : ℝ)) ⬝ᵥ gated (fun y i => T i y) (fun x i => if x = i then (1 : ℝ) else 0) [b, a]
      = T a b + 1 := by
  rw [gates_read_interaction]
  simp [dotProduct]

/-- In particular whether the two signs agree, which no sum of single terms reads. -/
theorem gates_read_agreement [Fintype σ] [DecidableEq σ] (a b : σ) :
    (fun _ => (1 : ℝ)) ⬝ᵥ gated (fun y i => if i = y then (1 : ℝ) else 0)
        (fun x i => if x = i then (1 : ℝ) else 0) [b, a]
      = (if a = b then 1 else 0) + 1 := by
  exact gates_read_any_pair_table (fun i y => if i = y then (1 : ℝ) else 0) a b

/-- The gated field of `n` numbers is an operator model of `n + 1`: the spare number stays one and lets
each sign add its image. -/
theorem gated_is_operator_model [Fintype n] [DecidableEq n] (g v : σ → n → ℝ) (r : n → ℝ) (w : List σ) :
    value (Sum.elim r (fun _ : Unit => 0))
        (fun x => Matrix.fromBlocks (Matrix.diagonal (g x)) (Matrix.of fun i (_ : Unit) => v x i) 0 1)
        (Sum.elim 0 (fun _ : Unit => 1)) w
      = r ⬝ᵥ gated g v w := by
  have key : ∀ w : List σ,
      op (fun x => Matrix.fromBlocks (Matrix.diagonal (g x)) (Matrix.of fun i (_ : Unit) => v x i) 0 1) w
          *ᵥ Sum.elim (0 : n → ℝ) (fun _ : Unit => (1 : ℝ))
        = Sum.elim (gated g v w) (fun _ : Unit => (1 : ℝ)) := by
    intro w
    induction w with
    | nil => simp [op, gated]
    | cons x w ih =>
      simp only [op, gated]
      rw [← Matrix.mulVec_mulVec, ih, Matrix.fromBlocks_mulVec]
      funext i
      cases i with
      | inl i => simp [Matrix.mulVec, dotProduct, Matrix.diagonal_apply]
      | inr u => simp [Matrix.mulVec, dotProduct]
  rw [value, key]
  simp [dotProduct, Fintype.sum_sum_type]

end Gated

end IlmTheory.Operators
