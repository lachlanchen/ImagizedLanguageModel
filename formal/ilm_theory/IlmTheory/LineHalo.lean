import Mathlib.Data.Int.Order.Basic
import Mathlib.Tactic.Convert

/-!
# Overlap for a strided page reader

One entry is a whole vertical feature column. The option records whether the
column is real or lies in the padding. A local rule must commute with a change
of origin, so a kernel using an absolute column number need not qualify.
-/
namespace IlmTheory.LineHalo

abbrev Field (A : Type*) := ℤ → Option A

variable {A B C : Type*}

def Near (x y : Field A) (i j r : ℤ) : Prop :=
  ∀ d : ℤ, -r ≤ d → d ≤ r → x (i+d) = y (j+d)

def Local (s r : ℤ) (f : Field A → Field B) : Prop :=
  ∀ (x y : Field A) (i j : ℤ), Near x y (s*i) (s*j) r → f x i = f y j

/-- Arbitrary deterministic arithmetic on the three input columns.
Padding values and vertical boundary conditions are part of the rule. -/
def stencil (s : ℤ) (f : Option A → Option A → Option A → Option B)
    (x : Field A) (i : ℤ) : Option B :=
  f (x (s*i + -1)) (x (s*i)) (x (s*i + 1))

theorem three (s : ℤ) (f : Option A → Option A → Option A → Option B) :
    Local s 1 (stencil s f) := by
  intro x y i j h
  have mid := h 0 (by decide) (by decide)
  simp only [Int.add_zero] at mid
  unfold stencil
  rw [h (-1) (by decide) (by decide), mid, h 1 (by decide) (by decide)]

theorem point (f : Option A → Option B) :
    Local 1 0 (fun x i => f (x i)) := by
  intro x y i j h
  simpa using congrArg f (h 0 (by decide) (by decide))

theorem widen {f : Field A → Field B} {s r R : ℤ} (h : Local s r f) (le : r ≤ R) :
    Local s R f := by
  intro x y i j hn
  apply h
  intro d hd hu
  exact hn d (by omega) (by omega)

theorem chain {f : Field A → Field B} {g : Field B → Field C} {s r q : ℤ}
    (stride : s = 1 ∨ s = 2) (hf : Local s r f) (hg : Local 1 q g) :
    Local s (r + s*q) (g ∘ f) := by
  intro x y i j h
  apply hg
  intro d hd hu
  apply hf
  intro e he hv
  rcases stride with hs | hs <;> subst s
  · have same := h (d+e) (by omega) (by omega)
    convert same using 2 <;> omega
  · have same := h (2*d+e) (by omega) (by omega)
    convert same using 2 <;> omega

/-- The bypass may add the original column, including a pointwise activation. -/
theorem skip {f : Field A → Field B} {g : Field B → Field A}
    (hf : Local 1 1 f) (hg : Local 1 1 g) (sum : Option A → Option A → Option A) :
    Local 1 2 (fun x i => sum (x i) (g (f x) i)) := by
  intro x y i j h
  have a := h 0 (by decide) (by decide)
  simp only [Int.one_mul, Int.add_zero] at a
  have b : g (f x) i = g (f y) j := chain (Or.inl rfl) hf hg x y i j h
  exact congrArg₂ sum a b

/-- The first convolution halves the width. Four subsequent convolutions
add two pixels each. Three residual branches add four pixels each. -/
theorem body {D E F : Type*} {a : Field A → Field B} {b : Field B → Field C}
    {c : Field C → Field D} {d : Field D → Field E} {e : Field E → Field F}
    {p q r : Field F → Field F}
    (ha : Local 2 1 a) (hb : Local 1 1 b) (hc : Local 1 1 c)
    (hd : Local 1 1 d) (he : Local 1 1 e)
    (hp : Local 1 2 p) (hq : Local 1 2 q) (hr : Local 1 2 r) :
    Local 2 21 (r ∘ q ∘ p ∘ e ∘ d ∘ c ∘ b ∘ a) := by
  have s : (2 : ℤ) = 1 ∨ (2 : ℤ) = 2 := Or.inr rfl
  exact chain s (chain s (chain s (chain s (chain s (chain s (chain s ha hb) hc) hd) he) hp) hq) hr

theorem heads {D E : Type*} {features : Field A → Field B}
    {loc : Field B → Field C} {out : Field C → Field D} {symbols : Field B → Field E}
    (a : Local 2 21 features) (b : Local 1 1 loc) (c : Local 1 0 out) (d : Local 1 0 symbols) :
    Local 2 23 (out ∘ loc ∘ features) ∧ Local 2 21 (symbols ∘ features) :=
  ⟨chain (Or.inr rfl) (chain (Or.inr rfl) a b) c, chain (Or.inr rfl) a d⟩

/-- Retain both heads in a single array before global post-processing. -/
theorem together {f : Field A → Field B} {g : Field A → Field C}
    (hf : Local 2 23 f) (hg : Local 2 21 g) :
    Local 2 23 (fun x i => some (f x i, g x i)) := by
  intro x y i j h
  exact congrArg some (Prod.ext (hf _ _ _ _ h) (widen hg (R := 23) (by decide) _ _ _ _ h))

/-- A crop with reset origin. Arguments count stride-two output columns. -/
def patch (x : ℤ → A) (a b : ℤ) : Field A := fun k =>
  if 0 ≤ k ∧ k < 2*(b-a) then some (x (2*a+k)) else none

theorem inside {x : ℤ → A} {n a b i : ℤ}
    (lo : 0 ≤ a) (hi : b ≤ n) (left : a = 0 ∨ a + 12 ≤ i)
    (right : b = n ∨ i + 11 < b) :
    Near (patch x 0 n) (patch x a b) (2*i) (2*(i-a)) 23 := by
  intro k hk hl
  unfold patch
  split <;> split
  · congr 2 <;> omega
  · omega
  · omega
  · rfl

theorem crop {x : ℤ → A} {n a b i : ℤ} {f : Field A → Field B}
    (h : Local 2 23 f) (lo : 0 ≤ a) (hi : b ≤ n)
    (left : a = 0 ∨ a + 12 ≤ i) (right : b = n ∨ i + 11 < b) :
    f (patch x 0 n) i = f (patch x a b) (i-a) :=
  h _ _ _ _ (inside lo hi left right)

/-- Each core may contain many output indices. Clip its halo to the image.
The downstream consumer sees the stitched sequence once and may depend on
all columns, including for tie-breaking and suppression of nearby peaks. -/
theorem assemble {x : ℤ → A} {n : ℕ} {f : Field A → Field B}
    (h : Local 2 23 f) (start stop : Fin n → ℤ)
    (hl : ∀ i, start i ≤ (i.val : ℤ)) (hr : ∀ i, (i.val : ℤ) < stop i)
    (post : (Fin n → Option B) → C) :
    post (fun i => f (patch x 0 n) i.val) =
    post (fun i => let a := max 0 (start i - 12)
                   let b := min (n : ℤ) (stop i + 11)
                   f (patch x a b) ((i.val : ℤ)-a)) := by
  apply congrArg post
  funext i
  have l := hl i
  have r := hr i
  apply crop h <;> omega

def Enough (l r : ℤ) : Prop :=
  ∀ {V W : Type} (f : Field V → Field W), Local 2 23 f →
    ∀ (x : ℤ → V) (n i : ℤ), 0 ≤ i → i < n →
    let a := max 0 (i-l)
    let b := min n (i+1+r)
    f (patch x 0 n) i = f (patch x a b) (i-a)

theorem extreme {d : ℤ} (h : -23 ≤ d) (k : d ≤ 23) :
    Local 2 23 (fun x i => (x (2*i+d) : Option Unit)) := by
  intro x y i j hn
  exact hn d h k

/-- Sharp universal overlap. Even a constant full row distinguishes either
under-sized halo by its padding. This lower bound concerns all local rules
of the stated radius, not the numerical winners of a particular checkpoint. -/
theorem sharp (l r : ℤ) : Enough l r ↔ 12 ≤ l ∧ 11 ≤ r := by
  constructor
  · intro h
    have L := h _ (extreme (d := -23) (by decide) (by decide)) (fun _ => ()) 25 12 (by decide) (by decide)
    have R := h _ (extreme (d := 23) (by decide) (by decide)) (fun _ => ()) 25 12 (by decide) (by decide)
    dsimp [patch] at L R
    constructor
    · by_contra lo
      split at L <;> first | omega | contradiction
    · by_contra hi
      split at R <;> first | omega | contradiction
  · intro lr V W f hf x n i _ _
    apply crop hf <;> omega


/-- Validity for a single crop of a line of length n, against every
stride-two rule of the given radius. The crop changes the origin by 2a. -/
def Valid (n a b i : ℤ) : Prop :=
  ∀ {V W : Type} (f : Field V → Field W), Local 2 23 f →
    ∀ x : ℤ → V, f (patch x 0 n) i = f (patch x a b) (i-a)

theorem edges {n a b i : ℤ} (lo : 0 ≤ a) (hi : b ≤ n)
    (p : 0 ≤ i) (q : i < n) :
    Valid n a b i ↔ (a = 0 ∨ a + 12 ≤ i) ∧ (b = n ∨ i + 11 < b) := by
  constructor
  · intro h
    have covers : ∀ z : ℤ, 0 ≤ z → z < 2*n → 2*i - 23 ≤ z → z ≤ 2*i + 23 →
        2*a ≤ z ∧ z < 2*b := by
      intro z hz hzn hzl hzr
      have eq := h _ (extreme (d := z-2*i) (by omega) (by omega)) (fun _ => ())
      dsimp [patch] at eq
      split at eq
      · split at eq <;> first | omega | contradiction
      · omega
    have hl := covers (max 0 (2*i-23)) (by omega) (by omega) (by omega) (by omega)
    have hr := covers (min (2*n-1) (2*i+23)) (by omega) (by omega) (by omega) (by omega)
    omega
  · intro h V W f hf x
    exact crop hf lo hi h.1 h.2

/-- A sequence of k independent crops covers [0,v) without a hole.
Each uses at most 512 stride-two sites (1,024 input columns). -/
inductive Cover (n : ℤ) : ℕ → ℤ → Prop where
  | start : Cover n 0 0
  | next {k : ℕ} {u v a b : ℤ} (before : Cover n k u)
     (first : 0 ≤ u) (positive : u < v) (last : v ≤ n)
     (lo : 0 ≤ a) (hi : b ≤ n) (cap : b - a ≤ 512)
     (ok : ∀ i, u ≤ i → i < v → Valid n a b i) : Cover n (k+1) v

/-- A finished cover or its most advanced unfinished frontier. -/
theorem frontier {n v : ℤ} {k : ℕ} (h : Cover n k v) :
    n ≤ 489*(k : ℤ)+23 ∨ v ≤ 489*(k : ℤ)+12 := by
  induction h with
  | start => right; omega
  | @next k u v a b _ first positive last lo hi cap ok ih =>
    have left := ((edges lo hi first (by omega)).mp (ok u (by omega) (by omega))).1
    have right := ((edges (i := v-1) lo hi (by omega) (by omega)).mp
        (ok (v-1) (by omega) (by omega))).2
    omega

/-- The first tile begins at zero. Until the final step the retained
frontier advances by 489. The final tile may keep its right edge. -/
theorem construct {n : ℤ} (hn : 0 < n) (k : ℕ) :
    (∃ m : ℕ, m ≤ k+1 ∧ Cover n m n) ∨
      (Cover n (k+1) (489*(k : ℤ)+501) ∧ 489*(k : ℤ)+512 < n) := by
  induction k with
  | zero =>
    by_cases h : n ≤ 512
    · left
      refine ⟨1, by omega, Cover.next (a := 0) (b := n) Cover.start (by omega)
        (by omega) (by omega) (by omega) (by omega) (by omega) ?_⟩
      intro i p q
      exact (edges (by omega) (by omega) p q).mpr ⟨Or.inl rfl, Or.inl rfl⟩
    · right
      refine ⟨Cover.next (a := 0) (b := 512) Cover.start (by omega) (by omega)
        (by omega) (by omega) (by omega) (by omega) ?_, by omega⟩
      intro i p q
      apply (edges (by omega) (by omega) (by omega) (by omega)).mpr
      omega
  | succ k ih =>
    rcases ih with ⟨m, hm, prev⟩ | ⟨prev, more⟩
    · exact Or.inl ⟨m, by omega, prev⟩
    · let a := 489*((k : ℤ)+1)
      by_cases h : n ≤ a+512
      · left
        refine ⟨k+1+1, by omega, Cover.next (a := a) (b := n) prev (by omega)
          (by omega) (by omega) (by omega) (by omega) (by omega) ?_⟩
        intro i p q
        apply (edges (by omega) (by omega) (by omega) (by omega)).mpr
        omega
      · right
        refine ⟨Cover.next (a := a) (b := a+512) prev (by omega)
          (by omega) (by omega) (by omega) (by omega) (by omega) ?_, by omega⟩
        intro i p q
        apply (edges (by omega) (by omega) (by omega) (by omega)).mpr
        omega

/-- Necessary and sufficient number of independent tile evaluations. -/
theorem optimal {n : ℤ} (hn : 0 < n) (k : ℕ) :
    (∃ m : ℕ, m ≤ k ∧ Cover n m n) ↔ 0 < k ∧ n ≤ 489*(k : ℤ)+23 := by
  constructor
  · rintro ⟨m, ht, h⟩
    have bound := frontier h
    cases h <;> omega
  · rintro ⟨p,h⟩
    cases k with
    | zero => omega
    | succ k =>
      rcases construct hn k with done | ⟨_, impossible⟩
      · exact done
      · omega

end IlmTheory.LineHalo
