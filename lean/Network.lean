/-
Lower bounds for whole networks, for src/certsyn/floors.py.

Modules send packets to links, which form trees. Every module has a floor, which Observation.lean
derives from the type of its code. The theorem `network` puts the floors together:

    loss of the network per step  ≥  sum of the floors + what the links would lose if they were empty
                                     and every module sent a packet with chance (offered - floor),

on average over the steps at which the modules start, up to a constant divided by the number of these
starts. `queue` is the same for the packets that a link holds.

    lean -o Observation.olean Observation.lean && LEAN_PATH=. lean Network.lean
-/
import Observation

namespace Certsyn.Network

open Certsyn.Observation

/-! ### Sums and averages -/

def sum : Nat → (Nat → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => sum n f + f n

theorem sum_congr {n : Nat} {f g : Nat → Rat} (h : ∀ i < n, f i = g i) : sum n f = sum n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sum]; rw [ih fun i hi => h i (by omega), h n (by omega)]

theorem sum_le {n : Nat} {f g : Nat → Rat} (h : ∀ i < n, f i ≤ g i) : sum n f ≤ sum n g := by
  induction n with
  | zero => simp [sum]
  | succ n ih =>
    have a := ih fun i hi => h i (by omega)
    have b := h n (by omega)
    simp only [sum]; grind

theorem sum_add (n : Nat) (f g : Nat → Rat) : sum n (fun i => f i + g i) = sum n f + sum n g := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum, ih]; grind

theorem sum_mul (n : Nat) (a : Rat) (f : Nat → Rat) : sum n (fun i => a * f i) = a * sum n f := by
  induction n with
  | zero => simp [sum]
  | succ n ih => simp only [sum, ih]; grind

theorem sum_const (n : Nat) (a : Rat) : sum n (fun _ => a) = n * a := by
  induction n with
  | zero => simp [sum]
  | succ n ih =>
    have : ((n + 1 : Nat) : Rat) = n + 1 := by simp
    simp only [sum, ih, this]; grind

theorem sum_swap (n m : Nat) (f : Nat → Nat → Rat) :
    sum n (fun i => sum m fun j => f i j) = sum m fun j => sum n fun i => f i j := by
  induction n with
  | zero => simp only [sum]; rw [sum_const]; grind
  | succ n ih => simp only [sum, ih, sum_add]

/-- The average of the first `T` values. -/
def avg (T : Nat) (f : Nat → Rat) : Rat := (T : Rat)⁻¹ * sum T f

theorem inv_mul {T : Nat} (hT : 0 < T) : (T : Rat)⁻¹ * T = 1 :=
  Rat.inv_mul_cancel _ (by have : (0 : Rat) < T := by exact_mod_cast hT
                           grind)

theorem inv_nonneg (T : Nat) : (0 : Rat) ≤ (T : Rat)⁻¹ := by
  by_cases c : 0 < T
  · exact Rat.le_of_lt (Rat.inv_pos.mpr (by exact_mod_cast c))
  · have : T = 0 := by omega
    subst this; simp

theorem avg_const {T : Nat} (hT : 0 < T) (a : Rat) : avg T (fun _ => a) = a := by
  have := inv_mul hT
  simp only [avg, sum_const]; grind

theorem avg_add (T : Nat) (f g : Nat → Rat) : avg T (fun i => f i + g i) = avg T f + avg T g := by
  simp only [avg, sum_add]; grind

theorem avg_mul (T : Nat) (a : Rat) (f : Nat → Rat) : avg T (fun i => a * f i) = a * avg T f := by
  simp only [avg, sum_mul]; grind

theorem avg_le {T : Nat} {f g : Nat → Rat} (h : ∀ i < T, f i ≤ g i) : avg T f ≤ avg T g :=
  Rat.mul_le_mul_of_nonneg_left (sum_le h) (inv_nonneg T)

theorem avg_sum (T n : Nat) (f : Nat → Nat → Rat) :
    avg T (fun s => sum n fun i => f i s) = sum n fun i => avg T (f i) := by
  simp only [avg, sum_mul, sum_swap T n fun s i => f i s]

/-! ### Links -/

/-- `source m` is what module `m` sends to this tree. `both` brings two streams together. A link
sends up to `rate` packets per step and keeps up to `room` of the others, or all of them. -/
inductive Net where
  | source (m : Nat)
  | both (a b : Net)
  | link (name rate : Nat) (room : Option Nat) (a : Net)

/-- What does not fit. -/
def over : Option Nat → Nat → Nat
  | none, _ => 0
  | some k, n => n - k

/-- The packets that leave a tree in a step in which link `l` held `q l` packets and module `m` sends `d m`. -/
def out (q d : Nat → Nat) : Net → Nat
  | .source m => d m
  | .both a b => out q d a + out q d b
  | .link l rate _ a => min rate (q l + out q d a)

/-- The packets that all links of the tree lose in this step. -/
def lost (q d : Nat → Nat) : Net → Nat
  | .source _ => 0
  | .both a b => lost q d a + lost q d b
  | .link l rate room a => lost q d a + over room (q l + out q d a - rate)

def empty : Nat → Nat := fun _ => 0

theorem over_mono (r : Option Nat) {a b : Nat} (h : a ≤ b) : over r a ≤ over r b := by
  cases r <;> simp only [over] <;> omega

/-- Whatever the links hold, at least as much leaves the tree and is lost as if they were empty. -/
theorem from_empty (q d : Nat → Nat) (n : Net) : out empty d n ≤ out q d n ∧ lost empty d n ≤ lost q d n := by
  induction n with
  | source m => exact ⟨Nat.le_refl _, Nat.le_refl _⟩
  | both a b iha ihb => simp only [out, lost]; omega
  | link l rate room a ih =>
    have := over_mono room (show empty l + out empty d a - rate ≤ q l + out q d a - rate by simp only [empty]; omega)
    simp only [out, lost, empty] at *; omega

def set (d : Nat → Nat) (m v : Nat) : Nat → Nat := fun j => if j = m then v else d j

theorem set_same (d : Nat → Nat) (m v : Nat) : set d m v m = v := by simp [set]
theorem set_other (d : Nat → Nat) {m j : Nat} (v : Nat) (h : j ≠ m) : set d m v j = d j := by simp [set, h]
theorem set_comm (d : Nat → Nat) {m j : Nat} (u v : Nat) (h : j ≠ m) : set (set d m u) j v = set (set d j v) m u := by
  funext i; simp only [set]; split <;> split <;> simp_all

def Net.modules : Net → List Nat
  | .source m => [m]
  | .both a b => a.modules ++ b.modules
  | .link _ _ _ a => a.modules

theorem unchanged (q d : Nat → Nat) {m : Nat} (v : Nat) (n : Net) (h : m ∉ n.modules) :
    out q (set d m v) n = out q d n ∧ lost q (set d m v) n = lost q d n := by
  induction n with
  | source j => simp only [Net.modules, List.mem_singleton] at h; simp only [out, lost, set_other d v (Ne.symm h), and_self]
  | both a b iha ihb =>
    simp only [Net.modules, List.mem_append, not_or] at h
    simp only [out, lost, iha h.1, ihb h.2, and_self]
  | link l rate room a ih => simp only [out, lost, ih h, and_self]

/-- One packet more from a module: it is lost, or leaves the tree, or stays. -/
theorem one_more (q d : Nat → Nat) (m : Nat) (n : Net) (h : n.modules.Nodup) :
    out q (set d m 0) n ≤ out q (set d m 1) n ∧ lost q (set d m 0) n ≤ lost q (set d m 1) n ∧
      out q (set d m 1) n + lost q (set d m 1) n ≤ out q (set d m 0) n + lost q (set d m 0) n + 1 := by
  induction n with
  | source j => simp only [out, lost, set]; split <;> omega
  | both a b iha ihb =>
    simp only [Net.modules, List.nodup_append] at h
    have ha := iha h.1
    have hb := ihb h.2.1
    simp only [out, lost]
    by_cases c : m ∈ a.modules
    · have c' : m ∉ b.modules := fun c' => h.2.2 m c m c' rfl
      have := unchanged q d 0 b c'; have := unchanged q d 1 b c'
      omega
    · have := unchanged q d 0 a c; have := unchanged q d 1 a c
      omega
  | link l rate room a ih =>
    have := ih h
    simp only [out, lost]
    cases room <;> simp only [over] <;> omega

/-- `ψ` grows by at most 1, and never falls, if one of the first `N` modules sends one packet more. -/
def Slope (N : Nat) (ψ : (Nat → Nat) → Rat) : Prop :=
  ∀ d m, m < N → ψ (set d m 0) ≤ ψ (set d m 1) ∧ ψ (set d m 1) ≤ ψ (set d m 0) + 1

theorem slope_lost (N : Nat) (n : Net) (h : n.modules.Nodup) : Slope N fun d => (lost empty d n : Rat) := by
  intro d m _
  have := one_more empty d m n h
  dsimp only
  constructor
  · exact_mod_cast this.2.1
  · have : lost empty (set d m 1) n ≤ lost empty (set d m 0) n + 1 := by omega
    exact_mod_cast this

/-- Whether at least `b` packets leave a tree. -/
theorem slope_out (N b : Nat) (n : Net) (h : n.modules.Nodup) :
    Slope N fun d => if b ≤ out empty d n then 1 else 0 := by
  intro d m _
  have := one_more empty d m n h
  dsimp only
  split <;> split <;> first | grind | omega

/-! ### Independent modules

`coins n p ψ d` is the expected value of `ψ` if module `m < n` sends one packet with probability `p m`,
independently, and the others send `d`. -/

def coins : Nat → (Nat → Rat) → ((Nat → Nat) → Rat) → (Nat → Nat) → Rat
  | 0, _, ψ, d => ψ d
  | n + 1, p, ψ, d => (1 - p n) * coins n p ψ (set d n 0) + p n * coins n p ψ (set d n 1)

theorem coins_congr {n : Nat} {p r : Nat → Rat} (h : ∀ m < n, p m = r m) (ψ d) : coins n p ψ d = coins n r ψ d := by
  induction n generalizing d with
  | zero => rfl
  | succ n ih => simp only [coins, h n (by omega), ih fun m hm => h m (by omega)]

theorem coins_set (n : Nat) (p : Nat → Rat) (ψ) (v : Nat) {m : Nat} (hm : n ≤ m) (d) :
    coins n p ψ (set d m v) = coins n p (fun d => ψ (set d m v)) d := by
  induction n generalizing d with
  | zero => rfl
  | succ n ih =>
    simp only [coins]
    rw [set_comm d v 0 (by omega : n ≠ m), set_comm d v 1 (by omega : n ≠ m), ih (by omega), ih (by omega)]

theorem coins_mono (n : Nat) {p : Nat → Rat} (hp : ∀ m < n, 0 ≤ p m ∧ p m ≤ 1) {φ ψ : (Nat → Nat) → Rat} {c : Rat}
    (h : ∀ d, φ d ≤ ψ d + c) (d) : coins n p φ d ≤ coins n p ψ d + c := by
  induction n generalizing d with
  | zero => exact h d
  | succ n ih =>
    have ih := ih fun m hm => hp m (by omega)
    have pn := hp n (by omega)
    have a := Rat.mul_le_mul_of_nonneg_left (ih (set d n 0)) (show 0 ≤ 1 - p n by grind)
    have b := Rat.mul_le_mul_of_nonneg_left (ih (set d n 1)) pn.1
    simp only [coins]; grind

/-- More chance to send costs at most as much. -/
theorem coins_slope (n : Nat) {p r : Nat → Rat} (hp : ∀ m < n, 0 ≤ p m ∧ p m ≤ 1) (hr : ∀ m < n, 0 ≤ r m ∧ r m ≤ 1)
    {ψ : (Nat → Nat) → Rat} (h : Slope n ψ) (d) :
    coins n r ψ d ≤ coins n p ψ d + sum n fun m => max (r m - p m) 0 := by
  induction n generalizing d ψ with
  | zero => simp only [coins, sum]; grind
  | succ n ih =>
    have hp' : ∀ m < n, 0 ≤ p m ∧ p m ≤ 1 := fun m hm => hp m (by omega)
    have hr' : ∀ m < n, 0 ≤ r m ∧ r m ≤ 1 := fun m hm => hr m (by omega)
    have h' : Slope n ψ := fun d m hm => h d m (by omega)
    have i0 := ih hp' hr' h' (set d n 0)
    have i1 := ih hp' hr' h' (set d n 1)
    have low : coins n p ψ (set d n 0) ≤ coins n p ψ (set d n 1) := by
      rw [coins_set n p ψ 0 (Nat.le_refl n), coins_set n p ψ 1 (Nat.le_refl n)]
      have := coins_mono n hp' (c := 0) (φ := fun d => ψ (set d n 0)) (ψ := fun d => ψ (set d n 1))
        (fun d => by have := (h d n (by omega)).1; grind) d
      grind
    have high : coins n p ψ (set d n 1) ≤ coins n p ψ (set d n 0) + 1 := by
      rw [coins_set n p ψ 0 (Nat.le_refl n), coins_set n p ψ 1 (Nat.le_refl n)]
      exact coins_mono n hp' (fun d => (h d n (by omega)).2) d
    have pn := hp n (by omega)
    have rn := hr n (by omega)
    have a0 := Rat.mul_le_mul_of_nonneg_left i0 (show 0 ≤ 1 - r n by grind)
    have a1 := Rat.mul_le_mul_of_nonneg_left i1 rn.1
    have key : (r n - p n) * (coins n p ψ (set d n 1) - coins n p ψ (set d n 0)) ≤ max (r n - p n) 0 := by
      by_cases c : r n ≤ p n
      · have := Rat.mul_le_mul_of_nonneg_left (show 0 ≤ coins n p ψ (set d n 1) - coins n p ψ (set d n 0) by grind)
          (show 0 ≤ p n - r n by grind)
        grind
      · have := Rat.mul_le_mul_of_nonneg_left (show coins n p ψ (set d n 1) - coins n p ψ (set d n 0) ≤ 1 by grind)
          (show 0 ≤ r n - p n by grind)
        grind
    simp only [coins, sum]; grind

/-! ### Starts

Module `m` starts `o m` steps before the network does. `starts n T F o` is the average of `F` over all
starts of the first `n` modules between 0 and `T - 1`. -/

def starts : Nat → Nat → ((Nat → Nat) → Rat) → (Nat → Nat) → Rat
  | 0, _, F, o => F o
  | n + 1, T, F, o => avg T fun s => starts n T F (set o n s)

theorem starts_congr (n T : Nat) {F G : (Nat → Nat) → Rat} (o) (h : ∀ o', (∀ j, n ≤ j → o' j = o j) → F o' = G o') :
    starts n T F o = starts n T G o := by
  induction n generalizing o with
  | zero => exact h o fun _ _ => rfl
  | succ n ih =>
    simp only [starts]
    congr 1; funext s
    exact ih _ fun o' e => h o' fun j hj => by rw [e j (by omega), set_other o s (by omega)]

theorem starts_add (n T : Nat) (F G : (Nat → Nat) → Rat) (o) :
    starts n T (fun o => F o + G o) o = starts n T F o + starts n T G o := by
  induction n generalizing o with
  | zero => rfl
  | succ n ih => simp only [starts, ih, avg_add]

theorem starts_mul (n T : Nat) (a : Rat) (F : (Nat → Nat) → Rat) (o) :
    starts n T (fun o => a * F o) o = a * starts n T F o := by
  induction n generalizing o with
  | zero => rfl
  | succ n ih => simp only [starts, ih, avg_mul]

theorem starts_const (n : Nat) {T : Nat} (hT : 0 < T) (a : Rat) (o) : starts n T (fun _ => a) o = a := by
  induction n generalizing o with
  | zero => rfl
  | succ n ih => simp only [starts, ih, avg_const hT]

theorem starts_sum (n k : Nat) {T : Nat} (hT : 0 < T) (F : Nat → (Nat → Nat) → Rat) (o) :
    starts n T (fun o => sum k fun i => F i o) o = sum k fun i => starts n T (F i) o := by
  induction k with
  | zero => simp only [sum, starts_const n hT]
  | succ k ih => simp only [sum, starts_add, ih]

theorem starts_le (n T : Nat) {F G : (Nat → Nat) → Rat} (h : ∀ o, F o ≤ G o) (o) : starts n T F o ≤ starts n T G o := by
  induction n generalizing o with
  | zero => exact h o
  | succ n ih => exact avg_le fun s _ => ih _

theorem starts_one {n m T : Nat} (hT : 0 < T) (hm : m < n) (u : Nat → Rat) (o) :
    starts n T (fun o => u (o m)) o = avg T u := by
  induction n generalizing o with
  | zero => omega
  | succ n ih =>
    simp only [starts]
    by_cases c : m = n
    · subst c
      congr 1; funext s
      rw [starts_congr m T _ (G := fun _ => u s) fun o' e => by rw [e m (Nat.le_refl m), set_same], starts_const m hT]
    · simp only [ih (by omega : m < n), avg_const hT]

/-- If every start is as likely as the others, module `m` sends with its average chance, independently. -/
theorem starts_coins (n : Nat) {T : Nat} (hT : 0 < T) (P : Nat → Nat → Rat) (ψ d o) :
    starts n T (fun o => coins n (fun m => P m (o m)) ψ d) o = coins n (fun m => avg T (P m)) ψ d := by
  induction n generalizing d o with
  | zero => rfl
  | succ n ih =>
    simp only [starts, coins]
    have : ∀ s, starts n T (fun o => (1 - P n (o n)) * coins n (fun m => P m (o m)) ψ (set d n 0) +
        P n (o n) * coins n (fun m => P m (o m)) ψ (set d n 1)) (set o n s) =
        (coins n (fun m => avg T (P m)) ψ (set d n 1) + -1 * coins n (fun m => avg T (P m)) ψ (set d n 0)) * P n s +
        coins n (fun m => avg T (P m)) ψ (set d n 0) := by
      intro s
      rw [starts_congr n T (G := fun o => (1 - P n s) * coins n (fun m => P m (o m)) ψ (set d n 0) +
        P n s * coins n (fun m => P m (o m)) ψ (set d n 1)) _ fun o' e => by rw [e n (Nat.le_refl n), set_same],
        starts_add, starts_mul, starts_mul, ih, ih]
      grind
    simp only [this, avg_add, avg_mul, avg_const hT]
    grind

/-! ### The bound -/

/-- What a module loses in excess of its floor on each output leaves the floor to be counted. -/
theorem sum_nonneg {n : Nat} {x : Nat → Rat} (h : ∀ t < n, 0 ≤ x t) : 0 ≤ sum n x := by
  have := sum_le h
  rw [sum_const] at this; grind

theorem excess {a f p l e : Rat} (h : a - e ≤ p + l) (hp : 0 ≤ p) (he : 0 ≤ e) :
    max (max (a - f) 0 - p) 0 ≤ max (l - f) 0 + e := by grind

theorem chance {a f : Rat} (ha : a ≤ 1) (hf : 0 ≤ f) : 0 ≤ max (a - f) 0 ∧ max (a - f) 0 ≤ 1 := by grind

theorem share (k : Nat) (x : Nat → Rat) (f : Rat) (hx : ∀ t < k, 0 ≤ x t) (hf : 0 ≤ f) :
    min (sum k x) f ≤ sum k x - sum k fun t => max (x t - f) 0 := by
  induction k with
  | zero => simp only [sum]; grind
  | succ k ih =>
    have := ih fun t ht => hx t (by omega)
    have := hx k (by omega)
    have := sum_nonneg fun t ht => hx t (by omega : t < k + 1)
    have := sum_nonneg (n := k) fun t ht => hx t (by omega)
    simp only [sum] at *; grind

/-- **The bound for any cost.** `N` modules send to `R` trees. In its step `s`, module `m` sends a packet to
tree `t` with probability `P t m s`, and is expected to lose `L t m s` of the packets for this tree. In `T` steps
it loses at least `f m * T - B` packets, and sends or loses at least `a t m * T - Q` of those for tree `t`.
Then the expected cost of the modules' losses and of any `ψ t` with slopes between 0 and 1 is, on average
over the starts, at least that of the floors. -/
theorem bound {N R T : Nat} (hT : 0 < T) {P L : Nat → Nat → Nat → Rat} {a : Nat → Nat → Rat} {f : Nat → Rat} {B Q : Rat}
    (hP : ∀ t m s, 0 ≤ P t m s ∧ P t m s ≤ 1) (hL : ∀ t m s, 0 ≤ L t m s) (hf : ∀ m, 0 ≤ f m) (ha : ∀ t m, a t m ≤ 1)
    (hB : 0 ≤ B) (hQ : 0 ≤ Q)
    (floor : ∀ m < N, T * f m - B ≤ sum T fun s => sum R fun t => L t m s)
    (keep : ∀ t < R, ∀ m < N, T * a t m - Q ≤ sum T fun s => P t m s + L t m s)
    {ψ : Nat → (Nat → Nat) → Rat} (hψ : ∀ t, Slope N (ψ t)) (d o) :
    sum N f + sum R (fun t => coins N (fun m => max (a t m - f m) 0) (ψ t) d) - (T : Rat)⁻¹ * (N * B + R * (N * Q)) ≤
      starts N T (fun o => sum N (fun m => sum R fun t => L t m (o m)) +
        sum R fun t => coins N (fun m => P t m (o m)) (ψ t) d) o := by
  have i0 := inv_nonneg T
  have i1 := inv_mul hT
  -- the averages over the starts
  have e1 : starts N T (fun o => sum N fun m => sum R fun t => L t m (o m)) o =
      sum N fun m => sum R fun t => avg T (L t m) := by
    rw [starts_sum N N hT]
    refine sum_congr fun m hm => ?_
    rw [starts_sum N R hT]
    exact sum_congr fun t _ => starts_one hT hm _ _
  have e2 : starts N T (fun o => sum R fun t => coins N (fun m => P t m (o m)) (ψ t) d) o =
      sum R fun t => coins N (fun m => avg T (P t m)) (ψ t) d := by
    rw [starts_sum N R hT]
    exact sum_congr fun t _ => starts_coins N hT _ _ _ _
  rw [starts_add, e1, e2]
  have p01 : ∀ t m, 0 ≤ avg T (P t m) ∧ avg T (P t m) ≤ 1 := fun t m => by
    have l := avg_le (T := T) (f := fun _ => 0) (g := P t m) fun s _ => (hP t m s).1
    have h := avg_le (T := T) (f := P t m) (g := fun _ => 1) fun s _ => (hP t m s).2
    rw [avg_const hT] at l h
    exact ⟨l, h⟩
  have l0 : ∀ t m, 0 ≤ avg T (L t m) := fun t m => by
    have l := avg_le (T := T) (f := fun _ => 0) (g := L t m) fun s _ => hL t m s
    rwa [avg_const hT] at l
  -- a tree
  have tree : ∀ t < R, coins N (fun m => max (a t m - f m) 0) (ψ t) d ≤ coins N (fun m => avg T (P t m)) (ψ t) d +
      ((sum N fun m => max (avg T (L t m) - f m) 0) + N * ((T : Rat)⁻¹ * Q)) := by
    intro t ht
    have h := coins_slope N (p := fun m => avg T (P t m)) (r := fun m => max (a t m - f m) 0) (fun m _ => p01 t m)
      (fun m _ => chance (ha t m) (hf m)) (hψ t) d
    have : (sum N fun m => max (max (a t m - f m) 0 - avg T (P t m)) 0) ≤
        sum N fun m => max (avg T (L t m) - f m) 0 + (T : Rat)⁻¹ * Q := by
      refine sum_le fun m hm => ?_
      have k := Rat.mul_le_mul_of_nonneg_left (keep t ht m hm) i0
      have k' : (T : Rat)⁻¹ * sum T (fun s => P t m s + L t m s) = avg T (P t m) + avg T (L t m) := by
        rw [← avg_add]; rfl
      have e : (T : Rat)⁻¹ * (T * a t m - Q) = a t m - (T : Rat)⁻¹ * Q := by grind
      rw [k', e] at k
      exact excess k (p01 t m).1 (Rat.mul_nonneg i0 hQ)
    rw [sum_add, sum_const] at this
    grind
  have trees := sum_le tree
  rw [sum_add, sum_add, sum_const, sum_swap R N] at trees
  -- a module
  have module : ∀ m < N, f m ≤ sum R (fun t => avg T (L t m)) + -1 * sum R (fun t => max (avg T (L t m) - f m) 0) +
      (T : Rat)⁻¹ * B := by
    intro m hm
    have k := Rat.mul_le_mul_of_nonneg_left (floor m hm) i0
    have k' : (T : Rat)⁻¹ * sum T (fun s => sum R fun t => L t m s) = sum R fun t => avg T (L t m) := by
      rw [← avg_sum]; rfl
    have s := share R (fun t => avg T (L t m)) (f m) (fun t _ => l0 t m) (hf m)
    have q := Rat.mul_nonneg i0 hB
    have e : (T : Rat)⁻¹ * (T * f m - B) = f m - (T : Rat)⁻¹ * B := by grind
    rw [k', e] at k
    generalize sum R (fun t => avg T (L t m)) = u at *
    generalize (T : Rat)⁻¹ * B = v at *
    grind
  have modules := sum_le module
  rw [sum_add, sum_add, sum_mul, sum_const] at modules
  grind

/-- Some start is at least as bad as the average. -/
theorem some_start (n : Nat) {T : Nat} (hT : 0 < T) (F : (Nat → Nat) → Rat) (o) :
    ∃ o', (∀ m < n, o' m < T) ∧ (∀ m, n ≤ m → o' m = o m) ∧ starts n T F o ≤ F o' := by
  have pick : ∀ f : Nat → Rat, ∃ s < T, avg T f ≤ f s := by
    intro f
    apply Classical.byContradiction
    intro c
    have less : ∀ s < T, f s < avg T f := fun s hs => Rat.not_le.mp fun h => c ⟨s, hs, h⟩
    have : ∀ k, 0 < k → k ≤ T → sum k f < k * avg T f := by
      intro k
      induction k with
      | zero => omega
      | succ k ih =>
        intro _ hk
        have a := less k (by omega)
        have e : ((k + 1 : Nat) : Rat) = k + 1 := by simp
        rw [e]
        by_cases z : k = 0
        · subst z; simp only [sum]; grind
        · have := ih (by omega) (by omega)
          simp only [sum]; grind
    have h := this T hT (Nat.le_refl T)
    have i1 := inv_mul hT
    have e : (T : Rat) * avg T f = sum T f := by simp only [avg]; grind
    rw [e] at h
    exact absurd h (by grind)
  induction n generalizing o with
  | zero => exact ⟨o, fun m hm => by omega, fun _ _ => rfl, Rat.le_refl⟩
  | succ n ih =>
    obtain ⟨s, hs, h⟩ := pick fun s => starts n T F (set o n s)
    obtain ⟨o', ho, same, h'⟩ := ih (set o n s)
    refine ⟨o', fun m hm => ?_, fun m hm => ?_, Rat.le_trans h h'⟩
    · by_cases c : m = n
      · subst c; rw [same m (Nat.le_refl m), set_same]; exact hs
      · exact ho m (by omega)
    · rw [same m (by omega), set_other _ _ (by omega)]

/-- What happens in one step of the network: the packets that the links hold and what the modules send, with
probabilities. Module `m` sends one packet to the tree with probability `p m`, independently. -/
def Independent (N : Nat) (p : Nat → Rat) (d : Nat → Nat) (Ω : List ((Nat → Nat) × (Nat → Nat) × Rat)) : Prop :=
  (∀ ω ∈ Ω, 0 ≤ ω.2.2) ∧ ∀ ψ : (Nat → Nat) → Rat,
    mean (Ω.map fun ω => ((ω.1, ω.2.1), ω.2.2)) (fun ω => ψ ω.2) = coins N p ψ d

theorem Independent.at_least {N p d Ω} (h : Independent N p d Ω) {ψ : (Nat → Nat) → Rat} {c : (Nat → Nat) → (Nat → Nat) → Rat}
    (hc : ∀ q d, ψ d ≤ c q d) :
    coins N p ψ d ≤ mean (Ω.map fun ω => ((ω.1, ω.2.1), ω.2.2)) fun ω => c ω.1 ω.2 := by
  rw [← h.2 ψ]
  refine mean_mono _ _ _ ?_ fun ω _ => hc ω.1.1 ω.1.2
  intro ω hω
  obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hω
  exact h.1 x hx

/-- The expected value of `c` in such a step. -/
def expect (Ω : List ((Nat → Nat) × (Nat → Nat) × Rat)) (c : (Nat → Nat) → (Nat → Nat) → Rat) : Rat :=
  mean (Ω.map fun ω => ((ω.1, ω.2.1), ω.2.2)) fun ω => c ω.1 ω.2

/-- **Network.** The modules and their numbers are as in `bound`. The links form the trees `net t`, and no
tree gets packets of one module on two ways. `Ω o t` is a step of tree `t` if the modules have the starts `o`:
the modules are independent, and the links can hold anything. Then the expected loss in this step, of modules
and links, is on average over the starts at least the sum of the floors and of what empty links would lose
if module `m` sent to tree `t` with probability `a t m - f m`. -/
theorem network {N R T : Nat} (hT : 0 < T) {P L : Nat → Nat → Nat → Rat} {a : Nat → Nat → Rat} {f : Nat → Rat} {B Q : Rat}
    (hP : ∀ t m s, 0 ≤ P t m s ∧ P t m s ≤ 1) (hL : ∀ t m s, 0 ≤ L t m s) (hf : ∀ m, 0 ≤ f m) (ha : ∀ t m, a t m ≤ 1)
    (hB : 0 ≤ B) (hQ : 0 ≤ Q)
    (floor : ∀ m < N, T * f m - B ≤ sum T fun s => sum R fun t => L t m s)
    (keep : ∀ t < R, ∀ m < N, T * a t m - Q ≤ sum T fun s => P t m s + L t m s)
    (net : Nat → Net) (once : ∀ t, (net t).modules.Nodup)
    (Ω : (Nat → Nat) → Nat → List ((Nat → Nat) × (Nat → Nat) × Rat)) (d)
    (step : ∀ o t, Independent N (fun m => P t m (o m)) d (Ω o t)) (o) :
    sum N f + sum R (fun t => coins N (fun m => max (a t m - f m) 0) (fun d => (lost empty d (net t) : Rat)) d) -
        (T : Rat)⁻¹ * (N * B + R * (N * Q)) ≤
      starts N T (fun o => sum N (fun m => sum R fun t => L t m (o m)) +
        sum R fun t => expect (Ω o t) fun q d => (lost q d (net t) : Rat)) o := by
  refine Rat.le_trans (bound hT hP hL hf ha hB hQ floor keep (fun t => slope_lost N _ (once t)) d o) ?_
  refine starts_le _ _ (fun o => ?_) _
  have := sum_le (n := R) fun t _ => (step o t).at_least (ψ := fun d => (lost empty d (net t) : Rat))
    (c := fun q d => (lost q d (net t) : Rat)) fun q d => by exact_mod_cast (from_empty q d (net t)).2
  simp only [expect]
  grind

/-- **Queue.** A link of this rate gets its packets from the tree `n`. After a step it holds `b > 0` or more
packets, if it has room for them, at least as often as `rate + b` packets come out of the empty tree, less
the packets that the modules lose in excess of their floors. -/
theorem queue {N T : Nat} (hT : 0 < T) {P L : Nat → Nat → Rat} {a f : Nat → Rat} {B Q : Rat}
    (hP : ∀ m s, 0 ≤ P m s ∧ P m s ≤ 1) (hL : ∀ m s, 0 ≤ L m s) (hf : ∀ m, 0 ≤ f m) (ha : ∀ m, a m ≤ 1)
    (hB : 0 ≤ B) (hQ : 0 ≤ Q)
    (floor : ∀ m < N, T * f m - B ≤ sum T (L m)) (keep : ∀ m < N, T * a m - Q ≤ sum T fun s => P m s + L m s)
    (n : Net) (once : n.modules.Nodup) (l rate b : Nat) (Ω : (Nat → Nat) → List ((Nat → Nat) × (Nat → Nat) × Rat)) (d)
    (step : ∀ o, Independent N (fun m => P m (o m)) d (Ω o)) (o) :
    sum N f + coins N (fun m => max (a m - f m) 0) (fun d => if rate + b ≤ out empty d n then 1 else 0) d -
        (T : Rat)⁻¹ * (N * B + N * Q) ≤
      starts N T (fun o => sum N (fun m => L m (o m)) +
        expect (Ω o) fun q d => if b ≤ q l + out q d n - rate ∨ b = 0 then 1 else 0) o := by
  have h := bound (R := 1) hT (P := fun _ => P) (L := fun _ => L) (a := fun _ => a) (fun _ => hP) (fun _ => hL) hf
    (fun _ => ha) hB hQ (by simp only [sum, Rat.zero_add]; exact floor) (fun _ _ => keep) (fun _ => slope_out N (rate + b) n once) d o
  simp only [sum, Rat.zero_add] at h
  have e : (T : Rat)⁻¹ * (N * B + ((1 : Nat) : Rat) * (N * Q)) = (T : Rat)⁻¹ * (N * B + N * Q) := by simp
  rw [e] at h
  refine Rat.le_trans h (starts_le _ _ (fun o => ?_) _)
  have := (step o).at_least (ψ := fun d => if rate + b ≤ out empty d n then 1 else 0)
    (c := fun q d => if b ≤ q l + out q d n - rate ∨ b = 0 then 1 else 0) fun q d => by
      have := (from_empty q d n).1
      split <;> split <;> first | grind | omega
  simp only [expect]
  grind

/-! ### Floors of Observation.lean

The expected loss of a program in its step `s` is the difference between two runs. -/

variable {X O S M : Type}

/-- The expected loss in step `s`, counted from 0, of a run from a given start. -/
def inStep (W : World X O M) (K : Sketch S M) (φ : Hist → Int) (x : X) (s₀ : S) (p : List M) (h : Hist) (s : Nat) : Rat :=
  run W K φ (s + 1) x s₀ p h - run W K φ s x s₀ p h

theorem mean_sub {A : Type} (r : List (A × Rat)) (f g : A → Rat) :
    mean r (fun o => f o - g o) = mean r f - mean r g := by
  induction r with
  | nil => simp only [mean]; grind
  | cons a r ih => simp only [mean, ih]; grind

theorem push_length (p : List M) (m : M) : (push p m).2.length = p.length := by
  cases p <;> simp [push]

/-- A floor also holds for the `T` steps that follow the first `t`. -/
theorem Floor.window {W : World X O M} {K : Sketch S M} {d : Nat} {w : View} {g : Rat} (F : Floor W K d w g) :
    ∃ B : Rat, 0 ≤ B ∧ ∀ φ, Respects d w φ → ∀ T t x s p h, p.length = d →
      T * g - B ≤ sum T fun i => inStep W K φ x s p h (t + i) := by
  obtain ⟨B, hB, F⟩ := F
  refine ⟨B, hB, fun φ r T t => ?_⟩
  have total : ∀ x s p h, (sum T fun i => inStep W K φ x s p h (t + i)) =
      run W K φ (t + T) x s p h - run W K φ t x s p h := by
    intro x s p h
    induction T with
    | zero => simp only [sum, Nat.add_zero]; grind
    | succ T ih =>
      have : inStep W K φ x s p h (t + T) = run W K φ (t + (T + 1)) x s p h - run W K φ (t + T) x s p h := rfl
      simp only [sum]; rw [ih, this]; grind
  have key : ∀ t x s p h, p.length = d → T * g - B ≤ run W K φ (t + T) x s p h - run W K φ t x s p h := by
    intro t
    induction t with
    | zero =>
      intro x s p h hp
      have := F φ r T x s p h hp
      simp only [Nat.zero_add, run]; grind
    | succ t ih =>
      intro x s p h hp
      have e : t + 1 + T = (t + T) + 1 := by omega
      simp only [e, run]
      rw [← mean_sub]
      have one := mean_shift (W.law x) (fun _ => 0) (T * g - B)
      have zero : mean (W.law x) (fun _ => (0 : Rat)) = 0 := by
        generalize W.law x = r
        induction r with
        | nil => rfl
        | cons a r ih => simp only [mean, ih]; grind
      rw [(W.prob x).2, zero] at one
      have : (T : Rat) * g - B = mean (W.law x) fun _ => (T * g - B) + 0 := by grind
      rw [this]
      refine mean_mono _ _ _ (W.prob x).1 fun o _ => ?_
      have := ih (W.next x o.1 (push p (K.send s (W.seen x o.1) (φ (W.seen x o.1 :: h)))).1)
        (K.step s (W.seen x o.1) (φ (W.seen x o.1 :: h))) (push p (K.send s (W.seen x o.1) (φ (W.seen x o.1 :: h)))).2
        (W.seen x o.1 :: h) (by rw [push_length, hp])
      grind
  intro x s p h hp
  rw [total]
  exact key t x s p h hp

end Certsyn.Network

#print axioms Certsyn.Network.network
#print axioms Certsyn.Network.queue
#print axioms Certsyn.Network.Floor.window
#print axioms Certsyn.Network.some_start
