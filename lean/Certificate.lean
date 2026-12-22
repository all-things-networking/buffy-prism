/-
A checker for certsyn's certificates, with a proof that it is right.

A certificate is a file of integers. It holds a switch, as a finite set of states with the moves a
program can choose in each one, and up to two proofs: that one program's long-run cost is at most
some number, and that every program's is at least some number. `Data.check` tests the file with
integer arithmetic, so nothing is rounded. `certified` says what a passed check means.

Trusted: Lean, the reader of the file at the end, and that the file describes the switch.
-/

namespace Certsyn

/-- The expected value of `f` over next states with their probabilities. -/
def mean : List (Nat × Rat) → (Nat → Rat) → Rat
  | [], _ => 0
  | (j, p) :: r, f => p * f j + mean r f

/-- One way to go on from a state: what it costs, and the next states with their probabilities. -/
structure Move where
  cost : Rat
  next : List (Nat × Rat)

/-- The moves that a program can choose from in each state. -/
abbrev Switch := Nat → List Move

/-- The expected costs that one decision in state `x` can lead to, if `R j t` says that `t` can be
reached from the next state `j`. A program may toss coins. -/
inductive Decide (M : Switch) (R : Nat → Rat → Prop) (x : Nat) : Rat → Prop
  | move (m : Move) (u : Nat → Rat) : m ∈ M x → (∀ q ∈ m.next, R q.1 (u q.1)) →
      Decide M R x (m.cost + mean m.next u)
  | coin (p a b : Rat) : 0 ≤ p → p ≤ 1 → Decide M R x a → Decide M R x b →
      Decide M R x (p * a + (1 - p) * b)

/-- `Can M k x t`: some program has the expected total cost `t` in `k` transitions from `x`. The
program may remember everything it has seen, because each next state gets its own `t`. -/
def Can (M : Switch) : Nat → Nat → Rat → Prop
  | 0, _, t => t = 0
  | k + 1, x, t => Decide M (Can M k) x t

/-- The expected total cost, in `k` transitions from `x`, of the program that always takes move
number `act x` in state `x`. -/
def total (M : Switch) (act : Nat → Nat) : Nat → Nat → Rat
  | 0, _ => 0
  | k + 1, x => match (M x)[act x]? with
    | some m => m.cost + mean m.next (total M act k)
    | none => 0

/-- The probabilities are not negative, add up to 1, and lead to states below `n`. -/
def Proper (n : Nat) (m : Move) : Prop :=
  (∀ q ∈ m.next, q.1 < n ∧ 0 ≤ q.2) ∧ mean m.next (fun _ => 1) = 1

theorem mean_mono (r : List (Nat × Rat)) (f g : Nat → Rat)
    (hp : ∀ q ∈ r, 0 ≤ q.2) (h : ∀ q ∈ r, f q.1 ≤ g q.1) : mean r f ≤ mean r g := by
  induction r with
  | nil => simp [mean]
  | cons a r ih =>
    have h1 := Rat.mul_le_mul_of_nonneg_left (h a (by simp)) (hp a (by simp))
    have h2 := ih (fun q hq => hp q (by simp [hq])) (fun q hq => h q (by simp [hq]))
    simp only [mean]
    grind

theorem mean_shift (r : List (Nat × Rat)) (f : Nat → Rat) (a : Rat) :
    mean r (fun j => a + f j) = a * mean r (fun _ => 1) + mean r f := by
  induction r with
  | nil => simp [mean]; grind
  | cons b r ih => simp only [mean, ih]; grind

/-- If every move of every state raises `cost + F` by at least `g`, no program costs less. -/
theorem lower {M : Switch} {n : Nat} {F : Nat → Rat} {g top : Rat}
    (proper : ∀ x < n, ∀ m ∈ M x, Proper n m) (htop : ∀ x < n, F x ≤ top)
    (h : ∀ x < n, ∀ m ∈ M x, g + F x ≤ m.cost + mean m.next F) :
    ∀ (k x : Nat) (t : Rat), x < n → Can M k x t → k * g + F x - top ≤ t := by
  intro k
  induction k with
  | zero =>
    intro x t hx ht
    have := htop x hx
    simp only [Can] at ht
    grind
  | succ k ih =>
    intro x t hx ht
    simp only [Can] at ht
    induction ht with
    | move m u hm hu =>
      have pm := proper x hx m hm
      have a := mean_mono m.next (fun j => (k * g - top) + F j) u (fun q hq => (pm.1 q hq).2)
        (fun q hq => by have := ih q.1 (u q.1) (pm.1 q hq).1 (hu q hq); grind)
      rw [mean_shift, pm.2] at a
      have b := h x hx m hm
      have : ((k + 1 : Nat) : Rat) = k + 1 := by simp
      grind
    | coin p a b h0 h1 _ _ ha hb =>
      have x1 := Rat.mul_le_mul_of_nonneg_left ha h0
      have x2 := Rat.mul_le_mul_of_nonneg_left hb (show 0 ≤ 1 - p by grind)
      grind

/-- If the program's own moves raise `cost + F` by at most `g`, it costs no more. -/
theorem upper {M : Switch} {n : Nat} {F : Nat → Rat} {g low : Rat} {act : Nat → Nat}
    (proper : ∀ x < n, ∀ m ∈ M x, Proper n m) (hlow : ∀ x < n, low ≤ F x)
    (h : ∀ x < n, ∃ m, (M x)[act x]? = some m ∧ m.cost + mean m.next F ≤ g + F x) :
    ∀ (k x : Nat), x < n → total M act k x ≤ k * g + F x - low := by
  intro k
  induction k with
  | zero => intro x hx; have := hlow x hx; simp only [total]; grind
  | succ k ih =>
    intro x hx
    obtain ⟨m, hm, b⟩ := h x hx
    have pm := proper x hx m (List.mem_of_getElem? hm)
    have a := mean_mono m.next (total M act k) (fun j => (k * g - low) + F j)
      (fun q hq => (pm.1 q hq).2) (fun q hq => by have := ih q.1 (pm.1 q hq).1; grind)
    rw [mean_shift, pm.2] at a
    have : ((k + 1 : Nat) : Rat) = k + 1 := by simp
    simp only [total, hm]
    grind

/-- The program `act` is one of the programs that `Can` speaks about. -/
theorem total_can {M : Switch} {n : Nat} {act : Nat → Nat}
    (proper : ∀ x < n, ∀ m ∈ M x, Proper n m) (h : ∀ x < n, ∃ m, (M x)[act x]? = some m) :
    ∀ (k x : Nat), x < n → Can M k x (total M act k x) := by
  intro k
  induction k with
  | zero => intro x _; simp [Can, total]
  | succ k ih =>
    intro x hx
    obtain ⟨m, hm⟩ := h x hx
    have mem := List.mem_of_getElem? hm
    simp only [Can, total, hm]
    exact .move m _ mem (fun q hq => ih q.1 ((proper x hx m mem).1 q hq).1)

/-! ### The file and its check -/

/-- One move in the file: `cost / (den * scale)`, and next states with probabilities `w / den`. -/
abbrev Row := Int × List (Nat × Nat)

structure Data where
  den : Nat
  scale : Nat
  moves : Array (List Row)
  /-- The program: the number of its move in every state. Empty if the file has no program. -/
  act : Array Nat
  /-- The function and the bound that prove `upper`, times `scale` and `den * scale`. -/
  high : Array Int
  most : Int
  /-- The same for `lower`. -/
  low : Array Int
  least : Int

namespace Data

def n (d : Data) : Nat := d.moves.size

def move (d : Data) (r : Row) : Move :=
  ⟨r.1 / (d.den * d.scale), r.2.map fun q => (q.1, q.2 / d.den)⟩

def switch (d : Data) : Switch := fun x => (d.moves.getD x []).map d.move

def program (d : Data) : Nat → Nat := fun x => d.act.getD x 0

def dot : List (Nat × Nat) → (Nat → Int) → Int
  | [], _ => 0
  | (j, w) :: r, f => w * f j + dot r f

def isProper (d : Data) (r : Row) : Bool :=
  r.2.all (fun q => decide (q.1 < d.n)) && decide (dot r.2 (fun _ => 1) = d.den)

def positive (d : Data) : Bool := decide (0 < d.den) && decide (0 < d.scale)

/-- Every state has a move. -/
def canMove (d : Data) : Bool := (List.range d.n).all fun x => (d.moves.getD x []) != []

def allProper (d : Data) : Bool :=
  d.positive && d.canMove && (List.range d.n).all fun x => (d.moves.getD x []).all d.isProper

def checkLow (d : Data) : Bool :=
  let F := fun x => d.low.getD x 0
  (List.range d.n).all fun x => (d.moves.getD x []).all fun r =>
    decide (d.least + d.den * F x ≤ r.1 + dot r.2 F)

def checkHigh (d : Data) : Bool :=
  let F := fun x => d.high.getD x 0
  (List.range d.n).all fun x => match (d.moves.getD x [])[d.program x]? with
    | some r => decide (r.1 + dot r.2 F ≤ d.most + d.den * F x)
    | none => false

theorem mean_dot (r : List (Nat × Nat)) (D S : Rat) (hD : 0 < D) (hS : 0 < S) (f : Nat → Int) :
    mean (r.map fun q => (q.1, (q.2 : Rat) / D)) (fun j => (f j : Rat) / S)
      = ((dot r f : Int) : Rat) / (D * S) := by
  induction r with
  | nil => simp [mean, dot]; grind
  | cons a r ih =>
    simp only [List.map, mean, dot, ih, Rat.intCast_add, Rat.intCast_mul]
    have : (((a.2 : Nat) : Int) : Rat) = (a.2 : Rat) := Rat.intCast_natCast _
    grind

theorem bounded (f : Nat → Rat) : ∀ n, ∃ a b, ∀ x < n, a ≤ f x ∧ f x ≤ b
  | 0 => ⟨0, 0, by simp⟩
  | n + 1 => by
    obtain ⟨a, b, h⟩ := bounded f n
    refine ⟨min a (f n), max b (f n), fun x hx => ?_⟩
    by_cases e : x = n
    · subst e; grind
    · have := h x (by omega); grind

variable {d : Data}

theorem pos (h : d.allProper = true) : (0 : Rat) < d.den ∧ (0 : Rat) < d.scale := by
  simp only [allProper, positive, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨by exact_mod_cast h.1.1.1, by exact_mod_cast h.1.1.2⟩

theorem isSwitch (h : d.allProper = true) : ∀ x < d.n, ∀ m ∈ d.switch x, Proper d.n m := by
  intro x hx m hm
  have hp := pos h
  simp only [allProper, Bool.and_eq_true, List.all_eq_true, List.mem_range] at h
  simp only [switch, List.mem_map] at hm
  obtain ⟨r, hr, rfl⟩ := hm
  have hr := h.2 x hx r hr
  simp only [isProper, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hr
  constructor
  · intro q hq
    simp only [move, List.mem_map] at hq
    obtain ⟨p, hp', rfl⟩ := hq
    refine ⟨hr.1 p hp', ?_⟩
    have : (0 : Rat) ≤ (p.2 : Rat) := by exact_mod_cast Nat.zero_le p.2
    simp only [Rat.div_def]
    exact Rat.mul_nonneg this (Rat.le_of_lt (Rat.inv_pos.mpr hp.1))
  · have e := mean_dot r.2 d.den 1 hp.1 (by decide) (fun _ => 1)
    simp only [move]
    rw [hr.2] at e
    have one : (fun _ : Nat => (((1 : Int) : Rat) / 1)) = fun _ => (1 : Rat) := by
      funext _; simp; grind
    rw [one] at e
    rw [e]
    have : (((d.den : Nat) : Int) : Rat) = (d.den : Rat) := Rat.intCast_natCast _
    grind

/-- There are programs: each state has a move, so `certified` never speaks about nothing. -/
theorem some_program (h : d.allProper = true) (k x : Nat) (hx : x < d.n) :
    ∃ t, Can d.switch k x t := by
  refine ⟨_, total_can (act := fun _ => 0) (isSwitch h) (fun y hy => ?_) k x hx⟩
  simp only [allProper, canMove, Bool.and_eq_true, List.all_eq_true, List.mem_range] at h
  have := h.1.2 y hy
  cases e : d.moves.getD y [] with
  | nil => simp [e] at this
  | cons r _ => exact ⟨d.move r, by simp [switch, e]⟩

/-- What a passed check means. The constant `B` does not depend on the number `k` of transitions, so
the average cost per transition of the program is at most `most / (den * scale) + B / k`, and that
of every program at least `least / (den * scale) - B / k`. -/
theorem certified (h : d.allProper = true) : ∃ B : Rat, ∀ (k x : Nat), x < d.n →
    (d.checkLow = true → ∀ t, Can d.switch k x t →
      k * ((d.least : Rat) / (d.den * d.scale)) - B ≤ t) ∧
    (d.checkHigh = true → Can d.switch k x (total d.switch d.program k x) ∧
      total d.switch d.program k x ≤ k * ((d.most : Rat) / (d.den * d.scale)) + B) := by
  obtain ⟨hD, hS⟩ := pos h
  have proper := isSwitch h
  obtain ⟨a1, b1, low⟩ := bounded (fun x => ((d.low.getD x 0 : Int) : Rat) / d.scale) d.n
  obtain ⟨a2, b2, high⟩ := bounded (fun x => ((d.high.getD x 0 : Int) : Rat) / d.scale) d.n
  have key : ∀ (r : Row) (F : Nat → Int),
      (d.move r).cost + mean (d.move r).next (fun j => (F j : Rat) / d.scale)
        = ((r.1 + dot r.2 F : Int) : Rat) / (d.den * d.scale) := by
    intro r F
    simp only [move, mean_dot r.2 d.den d.scale hD hS F, Rat.intCast_add]
    grind
  have hDS : (0 : Rat) < d.den * d.scale := Rat.mul_pos hD hS
  have scaled : ∀ (g f : Int), (g : Rat) / (d.den * d.scale) + (f : Rat) / d.scale
      = ((g + d.den * f : Int) : Rat) / (d.den * d.scale) := by
    intro g f
    simp only [Rat.intCast_add, Rat.intCast_mul]
    have : (((d.den : Nat) : Int) : Rat) = (d.den : Rat) := Rat.intCast_natCast _
    grind
  have divide : ∀ a b : Int, a ≤ b →
      (a : Rat) / (d.den * d.scale) ≤ (b : Rat) / (d.den * d.scale) := by
    intro a b hab
    have h1 : (a : Rat) ≤ b := Rat.intCast_le_intCast.mpr hab
    have h2 := Rat.mul_le_mul_of_nonneg_left h1 (Rat.le_of_lt (Rat.inv_pos.mpr hDS))
    simp only [Rat.div_def]
    grind
  refine ⟨max (b1 - a1) (b2 - a2), fun k x hx => ⟨fun hl t ht => ?_, fun hh => ?_⟩⟩
  · have := lower (F := fun x => ((d.low.getD x 0 : Int) : Rat) / d.scale)
      (g := (d.least : Rat) / (d.den * d.scale)) (top := b1) proper (fun x hx => (low x hx).2)
      (by
        intro x hx m hm
        simp only [switch, List.mem_map] at hm
        obtain ⟨r, hr, rfl⟩ := hm
        simp only [checkLow, List.all_eq_true, List.mem_range, decide_eq_true_eq] at hl
        rw [key r (fun j => d.low.getD j 0), scaled]
        exact divide _ _ (hl x hx r hr)) k x t hx ht
    have := (low x hx).1
    grind
  · have own : ∀ x < d.n, ∃ m, (d.switch x)[d.program x]? = some m ∧
        m.cost + mean m.next (fun j => ((d.high.getD j 0 : Int) : Rat) / d.scale)
          ≤ (d.most : Rat) / (d.den * d.scale) + ((d.high.getD x 0 : Int) : Rat) / d.scale := by
      intro x hx
      simp only [checkHigh, List.all_eq_true, List.mem_range] at hh
      have := hh x hx
      split at this
      · rename_i r hr
        simp only [decide_eq_true_eq] at this
        refine ⟨d.move r, by simp only [switch, List.getElem?_map, hr, Option.map], ?_⟩
        rw [key r (fun j => d.high.getD j 0), scaled]
        exact divide _ _ this
      · simp at this
    refine ⟨total_can proper (fun x hx => (own x hx).imp fun _ h => h.1) k x hx, ?_⟩
    have := upper (low := a2) proper (fun x hx => (high x hx).1) own k x hx
    have := (high x hx).2
    grind

end Data

/-! ### The reader -/

/-- The integers in a text, which are separated by single spaces or line ends. -/
partial def integers (b : ByteArray) : Array Int := go 0 0 false false #[]
where
  finish (value : Nat) (negative any : Bool) (out : Array Int) : Array Int :=
    if any then out.push (if negative then -value else value) else out
  go (i value : Nat) (negative any : Bool) (out : Array Int) : Array Int :=
    if h : i < b.size then
      let c := b[i]
      if 48 ≤ c ∧ c ≤ 57 then go (i + 1) (10 * value + (c.toNat - 48)) negative true out
      else go (i + 1) 0 (c = 45) false (finish value negative any out)
    else finish value negative any out

abbrev Read := StateT Nat (ReaderT (Array Int) (Except String))

def int : Read Int := do
  match (← read)[← get]? with
  | some v => modify (· + 1); pure v
  | none => throw "the file ends too early"

def nat : Read Nat := do
  let v ← int
  if v < 0 then throw "a negative number where none is allowed" else pure v.toNat

def many {α : Type} (n : Nat) (one : Read α) : Read (Array α) := do
  let mut out := Array.mkEmpty n
  for _ in [0:n] do out := out.push (← one)
  pure out

def data : Read Data := do
  let den ← nat
  let scale ← nat
  let n ← nat
  let moves ← many n do
    let k ← nat
    let rows ← many k do
      let cost ← int
      let size ← nat
      let next ← many size do pure ((← nat), (← nat))
      pure (cost, next.toList)
    pure rows.toList
  let program := (← nat) = 1
  let act ← many (if program then n else 0) nat
  let high ← many (if program then n else 0) int
  let most ← if program then int else pure 0
  let bound := (← nat) = 1
  let low ← many (if bound then n else 0) int
  let least ← if bound then int else pure 0
  pure ⟨den, scale, moves, act, high, most, low, least⟩

/-- `v / w` with twelve digits after the point, rounded up or down. -/
def decimal (v : Int) (w : Nat) (up : Bool) : String :=
  let t := v * 10 ^ 12
  let q := if up then -((-t) / (w : Int)) else t / (w : Int)
  let digits := toString (q.natAbs % 10 ^ 12)
  (if q < 0 then "-" else "") ++ toString (q.natAbs / 10 ^ 12) ++ "." ++
    "".pushn '0' (12 - digits.length) ++ digits

end Certsyn

open Certsyn in
def main (args : List String) : IO UInt32 := do
  let some path := args.head? | IO.eprintln "usage: certificate FILE"; return 2
  let numbers := integers (← IO.FS.readBinFile path)
  match (data.run 0).run numbers with
  | .error e => IO.eprintln e; return 2
  | .ok (d, used) =>
    if used ≠ numbers.size then IO.eprintln "the file is too long"; return 2
    if ¬ d.allProper then IO.println "REJECTED: not a switch"; return 1
    IO.println s!"states {d.n}"
    if ¬ d.high.isEmpty then
      if ¬ d.checkHigh then IO.println "REJECTED: the program's bound"; return 1
      IO.println s!"program at most {decimal d.most (d.den * d.scale) true}"
    if ¬ d.low.isEmpty then
      if ¬ d.checkLow then IO.println "REJECTED: the bound for every program"; return 1
      IO.println s!"every program at least {decimal d.least (d.den * d.scale) false}"
    return 0

#print axioms Certsyn.Data.certified
