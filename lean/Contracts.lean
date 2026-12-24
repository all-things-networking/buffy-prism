/-
Soundness of the contracts in src/certsyn/contracts.py.

A contract is a table `T` with P(k or more packets in n steps in a row) ≤ T n k, for every such window. `Has a T`
gives the contract `T` to a network `a` of modules and links, by the rules of contracts.py:

  source      a module has the contract that is written down for it
  larger      a contract may be replaced by a larger one. A window may use the value of a longer one, and every
              chance is at most 1
  part        some of the packets of a stream, for example those that go to another link
  apart       streams without a common source add up as independent numbers
  shared      with a common source, only a weaker sum holds
  link        what a link sends

  sound       every network meets the contracts that the rules give it, for all modules that meet theirs
  backlog     the chance that a link holds b packets or more

Modules appear only through their contracts, so the proof for a network stays valid when a module is replaced by
another one with the same contract.

Trusted: Lean, and that `held` and `sent` describe a link. Not covered: the moments that contracts.py uses for
long windows, its bounds on losses and waits, that the table it computes for a program is right, and rounding.

    lean -o Observation.olean Observation.lean && LEAN_PATH=. lean -o Network.olean Network.lean &&
    LEAN_PATH=. lean Contracts.lean
-/
import Network

namespace Certsyn.Contracts

open Certsyn.Observation (mean mean_mono)
open Certsyn.Network (sum sum_congr sum_le sum_add sum_mul)

/-! ### Links -/

/-- The packets in the `n` steps from `s`. -/
def window (a : Nat → Nat) (s : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => window a s n + a (s + n)

theorem window_add (a : Nat → Nat) (s m n : Nat) : window a s (m + n) = window a s m + window a (s + m) n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [← Nat.add_assoc]; simp only [window, ih, Nat.add_assoc]

theorem window_le {a b : Nat → Nat} (h : ∀ t, a t ≤ b t) (s n : Nat) : window a s n ≤ window b s n := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih => exact Nat.add_le_add ih (h _)

theorem window_long (a : Nat → Nat) (s : Nat) {n l : Nat} (h : n ≤ l) : window a s n ≤ window a s l := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h
  rw [window_add]; exact Nat.le_add_right _ _

theorem window_both (a b : Nat → Nat) (s n : Nat) :
    window (fun t => a t + b t) s n = window a s n + window b s n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [window, ih]; omega

/-- What a link keeps of `x` packets. It may have a limit. -/
def keep : Option Nat → Nat → Nat
  | none, x => x
  | some room, x => min room x

theorem keep_le (room : Option Nat) (x : Nat) : keep room x ≤ x := by
  cases room <;> simp only [keep] <;> omega

/-- What a link holds before step `t`. It sends `r` packets per step and keeps what `room` allows. -/
def held (r : Nat) (room : Option Nat) (a : Nat → Nat) : Nat → Nat
  | 0 => 0
  | t + 1 => keep room (held r room a t + a t - r)

def sent (r : Nat) (room : Option Nat) (a : Nat → Nat) (t : Nat) : Nat := min r (held r room a t + a t)

/-- A link that holds packets has had a window with more than it can send. -/
theorem burst {r : Nat} {room : Option Nat} {a : Nat → Nat} {t b : Nat} (hb : 0 < b) (h : b ≤ held r room a t) :
    ∃ n < t, b + (n + 1) * r ≤ window a (t - (n + 1)) (n + 1) := by
  induction t generalizing b with
  | zero => simp only [held] at h; omega
  | succ t ih =>
    simp only [held] at h
    have := keep_le room (held r room a t + a t - r)
    have h1 : b + r ≤ held r room a t + a t := by omega
    by_cases c : held r room a t = 0
    · refine ⟨0, by omega, ?_⟩
      have e : t + 1 - (0 + 1) = t := by omega
      simp only [window, e, Nat.add_zero]; omega
    · obtain ⟨n, hn, hw⟩ := ih (b := held r room a t) (by omega) (Nat.le_refl _)
      refine ⟨n + 1, by omega, ?_⟩
      have e : t + 1 - (n + 1 + 1) = t - (n + 1) := by omega
      have e' : t - (n + 1) + (n + 1) = t := by omega
      rw [e, window, e', Nat.add_mul (n + 1) 1 r]; omega

theorem sent_window (r : Nat) (room : Option Nat) (a : Nat → Nat) (s n : Nat) :
    window (sent r room a) s n + held r room a (s + n) ≤ held r room a s + window a s n := by
  induction n with
  | zero => simp [window]
  | succ n ih =>
    have : sent r room a (s + n) + held r room a (s + n + 1) ≤ held r room a (s + n) + a (s + n) := by
      have := keep_le room (held r room a (s + n) + a (s + n) - r)
      simp only [sent, held]; omega
    simp only [window, ← Nat.add_assoc]; omega

theorem sent_most (r : Nat) (room : Option Nat) (a : Nat → Nat) (s n : Nat) : window (sent r room a) s n ≤ n * r := by
  induction n with
  | zero => simp [window]
  | succ n ih =>
    have : sent r room a (s + n) ≤ r := Nat.min_le_left _ _
    simp only [window, Nat.add_mul]; omega

/-- What a link sends has come in a window that starts at the same time or earlier. -/
theorem departures (r : Nat) (room : Option Nat) (a : Nat → Nat) (s n : Nat) :
    ∃ m < s + 1, window (sent r room a) s n + m * r ≤ window a (s - m) (m + n) := by
  have h := sent_window r room a s n
  by_cases c : held r room a s = 0
  · exact ⟨0, by omega, by simp only [Nat.zero_mul, Nat.zero_add, Nat.sub_zero]; omega⟩
  · obtain ⟨m, hm, hw⟩ := burst (by omega) (Nat.le_refl (held r room a s))
    refine ⟨m + 1, by omega, ?_⟩
    have e : s - (m + 1) + (m + 1) = s := by omega
    rw [window_add, e]; omega

/-! ### Independent sources -/

section
variable {O : Type}

def put (o : Nat → O) (m : Nat) (x : O) : Nat → O := fun j => if j = m then x else o j

/-- The expected value of `F` when the sources below `N` have the laws `P`. -/
def draw (P : Nat → List (O × Rat)) : Nat → ((Nat → O) → Rat) → (Nat → O) → Rat
  | 0, F, o => F o
  | n + 1, F, o => mean (P n) fun x => draw P n F (put o n x)

structure Laws (P : Nat → List (O × Rat)) : Prop where
  pos : ∀ i, ∀ q ∈ P i, 0 ≤ q.2
  one : ∀ i, mean (P i) (fun _ => 1) = 1

theorem mean_add (r : List (O × Rat)) (f g : O → Rat) : mean r (fun x => f x + g x) = mean r f + mean r g := by
  induction r with
  | nil => simp only [mean]; grind
  | cons a r ih => simp only [mean, ih]; grind

theorem mean_mul (r : List (O × Rat)) (c : Rat) (f : O → Rat) : mean r (fun x => c * f x) = c * mean r f := by
  induction r with
  | nil => simp only [mean]; grind
  | cons a r ih => simp only [mean, ih]; grind

variable {P : Nat → List (O × Rat)}

theorem draw_le (h : Laws P) (n : Nat) {F G : (Nat → O) → Rat} (hF : ∀ o, F o ≤ G o) (o) :
    draw P n F o ≤ draw P n G o := by
  induction n generalizing o with
  | zero => exact hF o
  | succ n ih => exact mean_mono _ _ _ (h.pos n) fun _ _ => ih _

theorem draw_add (n : Nat) (F G : (Nat → O) → Rat) (o) :
    draw P n (fun o => F o + G o) o = draw P n F o + draw P n G o := by
  induction n generalizing o with
  | zero => rfl
  | succ n ih => simp only [draw, ih, mean_add]

theorem draw_mul (n : Nat) (c : Rat) (F : (Nat → O) → Rat) (o) :
    draw P n (fun o => c * F o) o = c * draw P n F o := by
  induction n generalizing o with
  | zero => rfl
  | succ n ih => simp only [draw, ih, mean_mul]

theorem draw_const (h : Laws P) (n : Nat) (c : Rat) (o) : draw P n (fun _ => c) o = c := by
  induction n generalizing o with
  | zero => rfl
  | succ n ih =>
    have := mean_mul (P n) c (fun _ => 1)
    simp only [Rat.mul_one, h.one n] at this
    simp only [draw, ih, this]

theorem draw_sum (h : Laws P) (n k : Nat) (F : Nat → (Nat → O) → Rat) (o) :
    draw P n (fun o => sum k fun i => F i o) o = sum k fun i => draw P n (F i) o := by
  induction k with
  | zero => simp only [sum, draw_const h]
  | succ k ih => simp only [sum, draw_add, ih]

/-- `X` depends on the sources in `S` only. -/
def On {A : Type} (S : List Nat) (X : (Nat → O) → A) : Prop := ∀ o o', (∀ i ∈ S, o i = o' i) → X o = X o'

theorem draw_on {S : List Nat} {F : (Nat → O) → Rat} (h : On S F) (n : Nat) : On S (draw P n F) := by
  induction n with
  | zero => exact h
  | succ n ih =>
    intro o o' e
    simp only [draw]
    congr 1; funext x
    exact ih _ _ fun i hi => by simp only [put]; split <;> simp_all

theorem put_on {A : Type} {S : List Nat} {X : (Nat → O) → A} (h : On S X) {n : Nat} (hn : n ∉ S) (o) (x : O) :
    X (put o n x) = X o :=
  h _ _ fun i hi => by have : i ≠ n := fun e => hn (e ▸ hi)
                       simp [put, this]

/-- Numbers without a common source are independent. -/
theorem draw_apart (h : Laws P) {S S' : List Nat} (d : ∀ i ∈ S, i ∉ S') {F G : (Nat → O) → Rat} (hF : On S F)
    (hG : On S' G) (n : Nat) (o) : draw P n (fun o => F o * G o) o = draw P n F o * draw P n G o := by
  induction n generalizing o with
  | zero => rfl
  | succ n ih =>
    simp only [draw, ih]
    have one (c : Rat) : mean (P n) (fun _ => c) = c := by
      have := mean_mul (P n) c (fun _ => 1)
      simpa only [Rat.mul_one, h.one n] using this
    by_cases c : n ∈ S
    · simp only [put_on (draw_on hG n) (d n c), one]
      have := mean_mul (P n) (draw P n G o) fun x => draw P n F (put o n x)
      simp only [Rat.mul_comm] at this ⊢; exact this
    · simp only [put_on (draw_on hF n) c, one, mean_mul]

/-! ### Chances -/

def ind (p : Prop) [Decidable p] : Rat := if p then 1 else 0

theorem ind_nonneg (p : Prop) [Decidable p] : 0 ≤ ind p := by simp only [ind]; split <;> grind
theorem ind_le {p q : Prop} [Decidable p] [Decidable q] (h : p → q) : ind p ≤ ind q := by
  simp only [ind]; split <;> split <;> grind

theorem sum_nonneg {n : Nat} {f : Nat → Rat} (h : ∀ i < n, 0 ≤ f i) : 0 ≤ sum n f := by
  induction n with
  | zero => simp [sum]
  | succ n ih =>
    have := ih fun i hi => h i (by omega)
    have := h n (by omega)
    simp only [sum]; grind

theorem ind_some {p : Prop} [Decidable p] {n : Nat} {q : Nat → Prop} [∀ i, Decidable (q i)] (h : p → ∃ i < n, q i) :
    ind p ≤ sum n fun i => ind (q i) := by
  by_cases c : p
  · obtain ⟨i, hi, hq⟩ := h c
    clear h
    induction n with
    | zero => omega
    | succ n ih =>
      have a := sum_nonneg (n := n) (f := fun i => ind (q i)) fun i _ => ind_nonneg _
      have b := ind_nonneg (q n)
      simp only [sum]
      by_cases e : i = n
      · subst e; simp only [ind, c, hq, ite_true] at a b ⊢; grind
      · have := ih (by omega); grind
  · have := sum_nonneg (n := n) (f := fun i => ind (q i)) fun i _ => ind_nonneg _
    simp only [ind, c, ite_false] at this ⊢; exact this

/-! ### The sum of two independent numbers -/

theorem cancel (x y : Rat) : x = y + (x - y) := by grind

/-- The tails of X + Y, when `T` and `S` are the tails of X and Y. -/
def conv (T S : Nat → Rat) (k : Nat) : Rat := sum k (fun i => (T i - T (i + 1)) * S (k - i)) + T k * S 0

theorem by_parts (T f : Nat → Rat) (n : Nat) :
    sum n (fun i => (T i - T (i + 1)) * f i) + T n * f n =
      T 0 * f 0 + sum n fun i => T (i + 1) * (f (i + 1) - f i) := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum]; grind

theorem steps (g : Nat → Rat) (x n : Nat) :
    sum n (fun i => ind (i + 1 ≤ x) * (g (i + 1) - g i)) = g (min x n) - g 0 := by
  induction n with
  | zero => simp only [sum, Nat.min_zero]; grind
  | succ n ih =>
    rw [sum, ih]
    by_cases c : n + 1 ≤ x
    · have a : min x n = n := by omega
      have b : min x (n + 1) = n + 1 := by omega
      simp only [ind, c, a, b, ite_true]; grind
    · have a : min x n = x := by omega
      have b : min x (n + 1) = x := by omega
      simp only [ind, c, a, b, ite_false]; grind

theorem conv_eq (T S : Nat → Rat) (k : Nat) :
    conv T S k = T 0 * S k + sum k fun i => T (i + 1) * (S (k - (i + 1)) - S (k - i)) := by
  have := by_parts T (fun i => S (k - i)) k
  simp only [Nat.sub_self, Nat.sub_zero] at this
  simp only [conv, this]

/-- `N` sources, and any outcomes for the others. -/
def chance (P : Nat → List (O × Rat)) (N : Nat) (o : Nat → O) (p : (Nat → O) → Prop) [∀ o, Decidable (p o)] : Rat :=
  draw P N (fun o => ind (p o)) o

theorem chance_le (h : Laws P) (N : Nat) (o) {p q : (Nat → O) → Prop} [∀ o, Decidable (p o)] [∀ o, Decidable (q o)]
    (hp : ∀ o, p o → q o) : chance P N o p ≤ chance P N o q := draw_le h N (fun o => ind_le (hp o)) o

theorem chance_nonneg (h : Laws P) (N : Nat) (o) (p : (Nat → O) → Prop) [∀ o, Decidable (p o)] :
    0 ≤ chance P N o p := by
  have := draw_le h N (fun o => ind_nonneg (p o)) o
  rwa [draw_const h] at this

theorem chance_le_one (h : Laws P) (N : Nat) (o) (p : (Nat → O) → Prop) [∀ o, Decidable (p o)] :
    chance P N o p ≤ 1 := by
  have := draw_le h N (F := fun o => ind (p o)) (G := fun _ => 1) (fun o => by simp only [ind]; split <;> grind) o
  rwa [draw_const h] at this

theorem chance_some (h : Laws P) (N : Nat) (o) {p : (Nat → O) → Prop} [∀ o, Decidable (p o)] {n : Nat}
    {q : Nat → (Nat → O) → Prop} [∀ i o, Decidable (q i o)] (hp : ∀ o, p o → ∃ i < n, q i o) :
    chance P N o p ≤ sum n fun i => chance P N o (q i) := by
  have := draw_le h N (fun o => ind_some (hp o)) o
  rwa [draw_sum h] at this

/-- The chances of the sum, exactly. -/
theorem chance_apart (h : Laws P) (N : Nat) (o) {S S' : List Nat} (d : ∀ i ∈ S, i ∉ S') {X Y : (Nat → O) → Nat}
    (hX : On S X) (hY : On S' Y) (k : Nat) :
    chance P N o (fun o => k ≤ X o + Y o) =
      conv (fun i => chance P N o fun o => i ≤ X o) (fun i => chance P N o fun o => i ≤ Y o) k := by
  have e : ∀ o, ind (k ≤ X o + Y o) =
      ind (k ≤ Y o) + sum k fun i => ind (i + 1 ≤ X o) * (ind (k - (i + 1) ≤ Y o) + (-1) * ind (k - i ≤ Y o)) := by
    intro o
    have s := steps (fun i => ind (k - i ≤ Y o)) (X o) k
    have a : ind (k - min (X o) k ≤ Y o) = ind (k ≤ X o + Y o) := by
      simp only [ind]; congr 1; apply propext; omega
    simp only [Nat.sub_zero, a] at s
    have b : (sum k fun i => ind (i + 1 ≤ X o) * (ind (k - (i + 1) ≤ Y o) + (-1) * ind (k - i ≤ Y o))) =
        sum k fun i => ind (i + 1 ≤ X o) * (ind (k - (i + 1) ≤ Y o) - ind (k - i ≤ Y o)) :=
      sum_congr fun i _ => by grind
    rw [b, s]; exact cancel _ _
  have on {A : Type} {S : List Nat} {Z : (Nat → O) → Nat} (hZ : On S Z) (f : Nat → A) : On S fun o => f (Z o) :=
    fun o o' e => congrArg f (hZ o o' e)
  have zero : chance P N o (fun o => 0 ≤ X o) = 1 := by
    simp only [chance, ind, Nat.zero_le, ite_true, draw_const h]
  rw [conv_eq, zero]
  simp only [chance, e, draw_add, draw_sum h]
  rw [Rat.one_mul]
  congr 1
  refine sum_congr fun i _ => ?_
  rw [draw_apart h d (on hX fun x => ind (i + 1 ≤ x))
    (on hY fun y => ind (k - (i + 1) ≤ y) + (-1) * ind (k - i ≤ y)), draw_add, draw_mul]
  grind

theorem conv_le {T T' S S' : Nat → Rat} (hT : ∀ i, T i ≤ T' i) (hS : ∀ i, S i ≤ S' i) (pos : ∀ i, 0 ≤ S i)
    (up : ∀ i j, i ≤ j → S j ≤ S i) (up' : ∀ i, T' (i + 1) ≤ T' i) (pos' : ∀ i, 0 ≤ T' i) (k : Nat) :
    conv T S k ≤ conv T' S' k := by
  have a : conv T S k ≤ conv T' S k := by
    rw [conv_eq, conv_eq]
    have x := Rat.mul_le_mul_of_nonneg_right (hT 0) (pos k)
    have y : (sum k fun i => T (i + 1) * (S (k - (i + 1)) - S (k - i))) ≤
        sum k fun i => T' (i + 1) * (S (k - (i + 1)) - S (k - i)) :=
      sum_le fun i _ => Rat.mul_le_mul_of_nonneg_right (hT _) (by have := up (k - (i + 1)) (k - i) (by omega); grind)
    grind
  have b : conv T' S k ≤ conv T' S' k := by
    have x := Rat.mul_le_mul_of_nonneg_left (hS 0) (pos' k)
    have y : (sum k fun i => (T' i - T' (i + 1)) * S (k - i)) ≤ sum k fun i => (T' i - T' (i + 1)) * S' (k - i) :=
      sum_le fun i _ => Rat.mul_le_mul_of_nonneg_left (hS _) (by have := up' i; grind)
    simp only [conv]; grind
  exact Rat.le_trans a b

/-! ### Networks and their contracts -/

abbrev Table := Nat → Nat → Rat

/-- `source m j` is output `j` of module `m`. `link r room a` sends `r` packets per step and keeps what `room` allows.
`part i a` has some of the packets of `a`. -/
inductive Net
  | source (m j : Nat)
  | join (a b : Net)
  | link (r : Nat) (room : Option Nat) (a : Net)
  | part (i : Nat) (a : Net)

def Net.sources : Net → List Nat
  | .source m _ => [m]
  | .join a b => a.sources ++ b.sources
  | .link _ _ a => a.sources
  | .part _ a => a.sources

/-- What the network sends per step. `M m j x` is what module `m` sends on its output `j` in outcome `x`. At most
`F i xs t` packets of step `t` are in part `i`, where `xs` are the outcomes of the sources of the whole stream. -/
def Net.out (M : Nat → Nat → O → Nat → Nat) (F : Nat → List O → Nat → Nat) : Net → (Nat → O) → Nat → Nat
  | .source m j, o => M m j (o m)
  | .join a b, o => fun t => a.out M F o t + b.out M F o t
  | .link r room a, o => sent r room (a.out M F o)
  | .part i a, o => fun t => min (a.out M F o t) (F i (a.sources.map o) t)

theorem Net.out_on (M : Nat → Nat → O → Nat → Nat) (F : Nat → List O → Nat → Nat) (a : Net) :
    On a.sources (a.out M F) := by
  induction a with
  | source m j => intro o o' e; simp only [Net.out, e m (by simp [Net.sources])]
  | join a b iha ihb =>
    intro o o' e
    simp only [Net.out]
    rw [iha o o' fun i hi => e i (by simp [Net.sources, hi]), ihb o o' fun i hi => e i (by simp [Net.sources, hi])]
  | link r room a ih => intro o o' e; simp only [Net.out, ih o o' e]
  | part i a ih =>
    intro o o' e
    have w : a.sources.map o = a.sources.map o' := List.map_congr_left e
    simp only [Net.out, ih o o' e, w]

def Meets (P : Nat → List (O × Rat)) (N : Nat) (o : Nat → O) (X : (Nat → O) → Nat → Nat) (T : Table) : Prop :=
  ∀ s n k, chance P N o (fun o => k ≤ window (X o) s n) ≤ T n k

/-- A stream that carries some of the packets of another one meets its contract. -/
theorem part (h : Laws P) {N : Nat} {o} {X Y : (Nat → O) → Nat → Nat} {T : Table} (m : Meets P N o Y T)
    (le : ∀ o t, X o t ≤ Y o t) : Meets P N o X T := fun s n k =>
  Rat.le_trans (chance_le h N o fun o hk => Nat.le_trans hk (window_le (le o) s n)) (m s n k)
end

/-- The typing rules. `C m j` is the contract of output `j` of module `m`. -/
inductive Has (C : Nat → Nat → Table) : Net → Table → Prop
  | source (m j) : Has C (.source m j) (C m j)
  | larger {a T U} (h : Has C a T) (le : ∀ n k, (∃ l, n ≤ l ∧ T l k ≤ U n k) ∨ 1 ≤ U n k) : Has C a U
  | part {a T} (i) (h : Has C a T) : Has C (.part i a) T
  | apart {a b T S} (ha : Has C a T) (hb : Has C b S) (d : ∀ i ∈ a.sources, i ∉ b.sources)
      (down : ∀ n k, T n (k + 1) ≤ T n k) : Has C (.join a b) fun n => conv (T n) (S n)
  | shared {a b T S U} (ha : Has C a T) (hb : Has C b S)
      (le : ∀ n k, ∃ i ≤ k + 1, T n i + S n (k + 1 - i) ≤ U n k) : Has C (.join a b) U
  | link {a T U r} (room) (h : Has C a T) (pos : ∀ n k, 0 ≤ U n k)
      (le : ∀ n k, k ≤ n * r → ∀ m, sum m (fun i => T (i + n) (k + i * r)) ≤ U n k) : Has C (.link r room a) U

variable {O : Type} {P : Nat → List (O × Rat)}

theorem sound (h : Laws P) (N : Nat) (o) {M : Nat → Nat → O → Nat → Nat}
    {F : Nat → List O → Nat → Nat} {C : Nat → Nat → Table}
    (meet : ∀ m j, Meets P N o (Net.out M F (.source m j)) (C m j)) {a : Net} {T : Table} (t : Has C a T) :
    Meets P N o (a.out M F) T := by
  induction t with
  | source m j => exact meet m j
  | larger _ le ih =>
    intro s n k
    rcases le n k with ⟨l, hl, q⟩ | q
    · exact Rat.le_trans (chance_le h N o fun _ hk => Nat.le_trans hk (window_long _ s hl)) (Rat.le_trans (ih s l k) q)
    · exact Rat.le_trans (chance_le_one h N o _) q
  | part i _ ih => exact Certsyn.Contracts.part h ih fun _ _ => Nat.min_le_left _ _
  | @apart a b T S _ _ d down iha ihb =>
    intro s n k
    have w : ∀ o, window ((Net.join a b).out M F o) s n = window (a.out M F o) s n + window (b.out M F o) s n :=
      fun o => window_both _ _ s n
    have on (c : Net) : On c.sources fun o => window (c.out M F o) s n := fun o o' e => by
      simp only [c.out_on M F o o' e]
    simp only [w]
    rw [chance_apart h N o d (on a) (on b) k]
    exact conv_le (fun i => iha s n i) (fun i => ihb s n i) (fun i => chance_nonneg h N o _)
      (fun i j hij => chance_le h N o fun o hj => Nat.le_trans hij hj) (down n)
      (fun i => Rat.le_trans (chance_nonneg h N o _) (iha s n i)) k
  | @shared a b T S U _ _ le iha ihb =>
    intro s n k
    obtain ⟨i, hi, l⟩ := le n k
    have w : ∀ o, window ((Net.join a b).out M F o) s n = window (a.out M F o) s n + window (b.out M F o) s n :=
      fun o => window_both _ _ s n
    have c := chance_some h N o (n := 2) (p := fun o => k ≤ window ((Net.join a b).out M F o) s n)
      (q := fun z o => if z = 0 then i ≤ window (a.out M F o) s n else k + 1 - i ≤ window (b.out M F o) s n)
      fun o hk => by
        rw [w] at hk
        by_cases c : i ≤ window (a.out M F o) s n
        · exact ⟨0, by omega, by simpa using c⟩
        · exact ⟨1, by omega, by simp; omega⟩
    simp only [sum, ite_true, Nat.one_ne_zero, ite_false] at c
    have x := iha s n i
    have y := ihb s n (k + 1 - i)
    grind
  | @link a T U r room _ pos le ih =>
    intro s n k
    by_cases c : k ≤ n * r
    · refine Rat.le_trans (chance_some h N o (n := s + 1)
        (q := fun m o => k + m * r ≤ window (a.out M F o) (s - m) (m + n)) fun o hk => ?_)
        (Rat.le_trans (sum_le fun m _ => ih (s - m) (m + n) (k + m * r)) (le n k c (s + 1)))
      obtain ⟨m, hm, hw⟩ := departures r room (a.out M F o) s n
      exact ⟨m, hm, Nat.le_trans (Nat.add_le_add_right hk _) hw⟩
    · refine Rat.le_trans (chance_le h N o (q := fun _ => False) fun o hk => ?_) ?_
      · exact c (Nat.le_trans hk (sent_most r room (a.out M F o) s n))
      · simp only [chance, ind, ite_false, draw_const h]; exact pos n k

/-- The chance that a link holds `b` packets or more. -/
theorem backlog (h : Laws P) (N : Nat) (o) {M : Nat → Nat → O → Nat → Nat}
    {F : Nat → List O → Nat → Nat} {C : Nat → Nat → Table}
    (meet : ∀ m j, Meets P N o (Net.out M F (.source m j)) (C m j)) {a : Net} {T : Table} (t : Has C a T)
    (r : Nat) (room : Option Nat) (s : Nat) {b : Nat} (hb : 0 < b) :
    chance P N o (fun o => b ≤ held r room (a.out M F o) s) ≤ sum s fun n => T (n + 1) (b + (n + 1) * r) :=
  Rat.le_trans (chance_some h N o (q := fun m o => b + (m + 1) * r ≤ window (a.out M F o) (s - (m + 1)) (m + 1))
    fun _ hk => burst hb hk) (sum_le fun _ _ => sound h N o meet t _ _ _)

#print axioms sound
#print axioms backlog
#print axioms part
