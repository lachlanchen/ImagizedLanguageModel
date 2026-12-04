import Mathlib

/-! # Sparse visual evidence on directed sign lines

One site carries a likelihood multiplier per sign. Missing ink supplies ones.
An observed next site multiplies the transitioned mass. There is no terminal
emission. All probabilities below condition on the supplied finite length.
-/

namespace IlmTheory.SignPosterior

variable {S : Type*} [Fintype S]

abbrev Weight (S : Type*) := S → ℝ
abbrev Transition (S : Type*) := S → S → ℝ

def trans (p s : Weight S) (r : Transition S) : Transition S :=
  fun a b => s a * p b + r a b

def forward (t : Transition S) (v e : Weight S) : Weight S :=
  fun b => e b * ∑ a, v a * t a b

def backward (t : Transition S) (e v : Weight S) : Weight S :=
  fun a => ∑ b, t a b * (e b * v b)

/-- The smoothing mass has one shared target distribution even when a row
has no counts. Its row factor depends only on the departure sign. -/
theorem smoothed_row (p : Weight S) (c : Transition S) (a b : S) :
    (c a b + 8 * p b) / ((∑ j, c a j) + 8) =
      (8 / ((∑ j, c a j) + 8)) * p b + c a b / ((∑ j, c a j) + 8) := by
  ring

/-- This smoothing is stochastic even when a departure sign had no successors. -/
theorem smoothed_stochastic (p : Weight S) (hp : (∑ b, p b) = 1)
    (c : Transition S) (hc : ∀ a b, 0 ≤ c a b) (a : S) :
    (∑ b, (c a b + 8 * p b) / ((∑ j, c a j) + 8)) = 1 := by
  rw [← Finset.sum_div, Finset.sum_add_distrib, ← Finset.mul_sum, hp, mul_one]
  apply div_self
  have h : 0 ≤ ∑ j, c a j := Finset.sum_nonneg fun j _ => hc a j
  linarith

/-- On a one-site pictured line the likelihood ratio restores the optical
distribution after multiplication by the initial empirical prior. -/
theorem initial_ratio (p q : Weight S) (hp : ∀ a, p a ≠ 0) (hq : (∑ a, q a) = 1) (i : S) :
    p i * (q i / p i) / (∑ a, p a * (q a / p a)) = q i := by
  have cancel (a : S) : p a * (q a / p a) = q a := by field_simp [hp a]
  simp_rw [cancel]
  rw [hq, div_one]

theorem forward_sparse (p s v e : Weight S) (r : Transition S) (b : S) :
    forward (trans p s r) v e b =
      e b * (p b * (∑ a, v a * s a) + ∑ a, v a * r a b) := by
  simp only [forward, trans, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
  congr 2
  funext a
  ring

theorem backward_sparse (p s v e : Weight S) (r : Transition S) (a : S) :
    backward (trans p s r) e v a =
      s a * (∑ b, p b * (e b * v b)) + ∑ b, r a b * (e b * v b) := by
  simp only [backward, trans, add_mul, Finset.sum_add_distrib, Finset.mul_sum, mul_assoc]

def leftMsg (t : Transition S) (start : Weight S) (es : List (Weight S)) :=
  es.foldl (forward t) start

def suffix (t : Transition S) (es : List (Weight S)) (terminal : Weight S) :=
  es.foldr (backward t) terminal

def mass (v w : Weight S) : ℝ := ∑ a, v a * w a

theorem step_adjoint (t : Transition S) (v e w : Weight S) :
    mass (forward t v e) w = mass v (backward t e w) := by
  simp only [mass, forward, backward, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring

/-- The same whole-path sum can be split at any observed site. -/
theorem cut_mass (t : Transition S) (v w : Weight S) (es : List (Weight S)) :
    mass (leftMsg t v es) w = mass v (suffix t es w) := by
  induction es generalizing v with
  | nil => rfl
  | cons e es ih =>
    exact (ih (forward t v e)).trans (step_adjoint t v e _)

/-- Explicit finite sets of sign paths after the state at the cut. -/
def Tail (S : Type*) : Nat → Type _
  | 0 => PUnit
  | n+1 => S × Tail S n

instance tailFinite (n : Nat) : Fintype (Tail S n) := by
  induction n with
  | zero => exact inferInstanceAs (Fintype PUnit)
  | succ n ih =>
    letI : Fintype (Tail S n) := ih
    exact inferInstanceAs (Fintype (S × Tail S n))

def pathWeight (t : Transition S) (w : Weight S) (a : S) :
    (es : List (Weight S)) → Tail S es.length → ℝ
  | [], _ => w a
  | e :: es, (b, rest) => (t a b * e b) * pathWeight t w b es rest

/-- The right message equals the sum of products over all individual paths.
The terminal vector can clamp a final state or assign unit stopping weight. -/
theorem suffix_enumerates (t : Transition S) (w : Weight S) (a : S) (es : List (Weight S)) :
    suffix t es w a = ∑ route : Tail S es.length, pathWeight t w a es route := by
  induction es generalizing a with
  | nil =>
    change w a = ∑ _ : PUnit, w a
    simp
  | cons e es ih =>
    change (∑ b, t a b * (e b * suffix t es w b)) =
      ∑ z : S × Tail S es.length, t a z.1 * e z.1 * pathWeight t w z.1 es z.2
    rw [Fintype.sum_prod_type]
    apply Finset.sum_congr rfl
    intro b _
    rw [ih b, ← mul_assoc, Finset.mul_sum]

/-- Weight of all paths whose state at the cut is i, with arbitrary right
continuation. Initial mass for the first pictured site is p times its evidence. -/
theorem clamped_site_mass [DecidableEq S] (t : Transition S) (v w : Weight S)
    (pre post : List (Weight S)) (i : S) :
    mass v (suffix t pre (fun j => if j = i then suffix t post w j else 0)) =
      leftMsg t v pre i * suffix t post w i := by
  rw [← cut_mass]
  simp [mass, mul_ite]

theorem full_partition (t : Transition S) (v : Weight S) (pre post : List (Weight S)) :
    mass (leftMsg t v pre) (suffix t post (fun _ => 1)) =
      mass v (suffix t (pre ++ post) (fun _ => 1)) := by
  rw [cut_mass]
  simp [suffix]

/-- Running both contractions on an arbitrary prefix and suffix gives the
normalized probability of all complete paths clamped to i at their cut. -/
theorem sparse_site_posterior [DecidableEq S] (p s v : Weight S) (r : Transition S)
    (pre post : List (Weight S)) (i : S) :
    let f := pre.foldl (fun prev e b =>
      e b * (p b * (∑ a, prev a * s a) + ∑ a, prev a * r a b)) v
    let b := post.foldr (fun e next a =>
      s a * (∑ j, p j * (e j * next j)) + ∑ j, r a j * (e j * next j)) (fun _ => 1)
    let t := trans p s r
    f i * b i / mass f b =
      mass v (suffix t pre (fun j => if j = i then suffix t post (fun _ => 1) j else 0)) /
      mass v (suffix t (pre ++ post) (fun _ => 1)) := by
  dsimp only
  have ff : (fun (prev e : Weight S) b =>
      e b * (p b * (∑ a, prev a * s a) + ∑ a, prev a * r a b)) = forward (trans p s r) := by
    funext prev e b
    exact (forward_sparse p s prev e r b).symm
  have bb : (fun (e next : Weight S) a =>
      s a * (∑ j, p j * (e j * next j)) + ∑ j, r a j * (e j * next j)) = backward (trans p s r) := by
    funext e next a
    exact (backward_sparse p s next e r a).symm
  rw [ff, bb, clamped_site_mass, ← full_partition]
  rfl

noncomputable def pair (t : Transition S) (left e right : Weight S) (z : ℝ) (a b : S) :=
  left a * t a b * e b * right b / z

/-- Clamping adjacent states in the complete prefix/path sum gives exactly
the stated pair table, including its shared whole-line normalizer. -/
theorem clamped_pair_posterior [DecidableEq S] (t : Transition S) (v e : Weight S)
    (pre post : List (Weight S)) (a b : S) (z : ℝ) :
    mass v (suffix t pre (fun i => if i = a then backward t
      (fun j => if j = b then e j else 0) (suffix t post (fun _ => 1)) i else 0)) / z =
      pair t (leftMsg t v pre) e (suffix t post (fun _ => 1)) z a b := by
  rw [← cut_mass]
  simp [mass, pair, backward, mul_ite, ite_mul]
  ring

/-- The normalized adjacent pair table marginalizes to both adjacent site
posteriors under the same partition, including unpictured sites. -/
theorem pair_marginals (t : Transition S) (left e right : Weight S) (z : ℝ) (i : S) :
    (∑ b, pair t left e right z i b) = left i * backward t e right i / z ∧
    (∑ a, pair t left e right z a i) = forward t left e i * right i / z := by
  simp only [pair, backward, forward, ← Finset.sum_div, Finset.mul_sum, Finset.sum_mul]
  constructor <;> congr 1 <;> apply Finset.sum_congr rfl <;> intros <;> ring

theorem pair_normalized (t : Transition S) (left e right : Weight S)
    (nz : mass left (backward t e right) ≠ 0) :
    (∑ a, ∑ b, pair t left e right (mass left (backward t e right)) a b) = 1 := by
  simp_rw [(pair_marginals t left e right _ _).1]
  rw [← Finset.sum_div]
  exact div_self nz

/-- Positive per-message scalings cancel at each normalized site, even when
left and right messages used different scale factors. -/
theorem scaled_site (f b : Weight S) (x y : ℝ) (hx : x ≠ 0) (hy : y ≠ 0) (i : S) :
    (x * f i) * (y * b i) / mass (fun a => x * f a) (fun a => y * b a) =
    f i * b i / mass f b := by
  have fac : mass (fun a => x * f a) (fun a => y * b a) = (x*y) * mass f b := by
    simp only [mass, Finset.mul_sum]
    exact Finset.sum_congr rfl fun a _ => by ring
  rw [fac, show (x*f i) * (y*b i) = (x*y) * (f i*b i) by ring]
  exact mul_div_mul_left _ _ (mul_ne_zero hx hy)

theorem forward_scale (t : Transition S) (v e : Weight S) (k : ℝ) (i : S) :
    forward t (fun a => k * v a) e i = k * forward t v e i := by
  simp only [forward, Finset.mul_sum]
  exact Finset.sum_congr rfl fun a _ => by ring

theorem prefix_scale (t : Transition S) (v : Weight S) (es : List (Weight S)) (k : ℝ) (i : S) :
    leftMsg t (fun a => k * v a) es i = k * leftMsg t v es i := by
  induction es generalizing v with
  | nil => rfl
  | cons e es ih =>
    change leftMsg t (forward t (fun a => k * v a) e) es i = _
    rw [show forward t (fun a => k * v a) e = fun a => k * forward t v e a from
      funext (forward_scale t v e k)]
    exact ih (forward t v e)

noncomputable def scaledLeft (t : Transition S) (v : Weight S) (steps : List (Weight S × ℝ)) :=
  steps.foldl (fun prev step i => forward t prev step.1 i / step.2) v

/-- Multiplying back the recorded nonzero scales reconstructs every component
of the unnormalized forward vector. If the final vector sums to one, the
product (also including any initial normalization) recovers the partition. -/
theorem scale_product (t : Transition S) (v : Weight S) (steps : List (Weight S × ℝ))
    (h : ∀ step ∈ steps, step.2 ≠ 0) (i : S) :
    leftMsg t v (steps.map Prod.fst) i = (steps.map Prod.snd).prod * scaledLeft t v steps i := by
  induction steps generalizing v with
  | nil => simp [leftMsg, scaledLeft]
  | cons step steps ih =>
    rcases step with ⟨e,z⟩
    have nz : z ≠ 0 := h (e,z) (List.mem_cons_self ..)
    let next := fun a => forward t v e a / z
    have restore : forward t v e = fun a => z * next a := by
      funext a
      dsimp [next]
      field_simp
    simp only [List.map_cons, List.prod_cons, Prod.fst, Prod.snd]
    change leftMsg t (forward t v e) (steps.map Prod.fst) i =
      (z * (steps.map Prod.snd).prod) * scaledLeft t next steps i
    rw [restore, prefix_scale, ih next (fun st hs => h st (List.mem_cons_of_mem _ hs))]
    ring

/-- With only missing images the backward likelihood and the corresponding
likelihood factor of a row-stochastic chain are one in either orientation. -/
theorem missing_suffix (t : Transition S) (stoch : ∀ a, (∑ b, t a b) = 1)
    (n : Nat) (a : S) : suffix t (List.replicate n (fun _ => 1)) (fun _ => 1) a = 1 := by
  induction n generalizing a with
  | zero => rfl
  | succ n ih =>
    simp only [List.replicate_succ, suffix, List.foldr_cons, backward]
    change (∑ b, t a b * (1 * suffix t _ (fun _ => 1) b)) = 1
    simp [ih, stoch]

def along (t : Transition S) (a : S) : List S → ℝ
  | [] => 1
  | b :: rest => t a b * along t b rest

def endpoint (a : S) : List S → S
  | [] => a
  | b :: rest => endpoint b rest

omit [Fintype S] in
/-- Detailed balance makes the prior times every directed path product
invariant to reversal. Reattaching the same evidence to each state multiplies
both directions by the same product. -/
theorem reversible_path (p : Weight S) (t : Transition S)
    (db : ∀ a b, p a * t a b = p b * t b a) (a : S) (rest : List S) :
    p a * along t a rest = p (endpoint a rest) * along (Function.swap t) a rest := by
  induction rest generalizing a with
  | nil => rfl
  | cons b rest ih =>
    simp only [along, endpoint, Function.swap]
    calc
      _ = (p a * t a b) * along t b rest := by ring
      _ = t b a * (p b * along t b rest) := by rw [db a b]; ring
      _ = _ := by rw [ih b]; ring

/-- Two point-mass evidence factors expose exactly the directed pair flow.
Equality of all such forward and reversed probes characterizes detailed balance. -/
theorem two_site_probes_iff [DecidableEq S] (p : Weight S) (t : Transition S) :
    (∀ a b : S, mass (fun i => if i = a then p i else 0)
      (backward t (fun j => if j = b then 1 else 0) (fun _ => 1)) =
      mass (fun i => if i = b then p i else 0)
      (backward t (fun j => if j = a then 1 else 0) (fun _ => 1))) ↔
    ∀ a b, p a * t a b = p b * t b a := by
  simp [mass, backward, ite_mul, mul_ite]

end IlmTheory.SignPosterior
