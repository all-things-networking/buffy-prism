/-
Soundness of the types in src/certsyn/views.py.

A program decides once per step. What it sees of a queue is its length, or a bit "at least k packets".
A view says how old the newest observation is that a value may depend on, for every queue and label.

  sound       a value depends only on what its view allows
  carry       a proved lower bound on the loss ("floor") holds for every weaker view, and for every
              other delay if the sketch looks at the queues only through its gap
  floor_of    a function that satisfies one inequality per state proves a floor
  reject      no program whose type is below a floor keeps a loss limit under it
  on_time     a decision that is ready after stage k can be carried out d steps late if k ≤ (d + 1) p

Trusted: Lean, and that `run` describes the switch and `look` its observations.
-/

namespace Certsyn.Observation

/-! ### Views -/

/-- What a label shows of a queue's length: label 0 the length, label k the bit "at least k". -/
def look : Nat → Nat → Nat
  | 0, x => x
  | k + 1, x => if k + 1 ≤ x then 1 else 0

/-- One observation that is allowed, and all older ones: queue, label, age in steps. -/
structure Entry where
  queue : Nat
  label : Nat
  age : Nat
deriving DecidableEq

abbrev View := List Entry

/-- The view allows label `l` of queue `q` as it was `n` steps ago. -/
def Sees (w : View) (q l n : Nat) : Prop := ∃ e ∈ w, e.queue = q ∧ e.label = l ∧ e.age ≤ n

/-- `w` is weaker than `v`: all it allows can be computed from what `v` allows. -/
def Le (w v : View) : Prop := ∀ q l n, Sees w q l n → Sees v q l n ∨ Sees v q 0 n

/-- The view after a delay of `d` steps. -/
def later (d : Nat) (w : View) : View := w.map fun e => { e with age := e.age + d }

theorem sees_later {w : View} {q l n d : Nat} : Sees (later d w) q l n ↔ d ≤ n ∧ Sees w q l (n - d) := by
  constructor
  · rintro ⟨e, he, h1, h2, h3⟩
    obtain ⟨f, hf, rfl⟩ := List.mem_map.mp he
    simp only at h1 h2 h3
    exact ⟨by omega, f, hf, h1, h2, by omega⟩
  · rintro ⟨h, e, he, h1, h2, h3⟩
    exact ⟨_, List.mem_map.mpr ⟨e, he, rfl⟩, h1, h2, by simp only; omega⟩

theorem Le.refl (w : View) : Le w w := fun _ _ _ h => .inl h

theorem Le.trans {u v w : View} (a : Le u v) (b : Le v w) : Le u w := by
  intro q l n h
  rcases a q l n h with h | h
  · exact b q l n h
  · rcases b q 0 n h with h | h <;> exact .inr h

theorem Le.later {w v : View} (d : Nat) (h : Le w v) : Le (later d w) (later d v) := by
  intro q l n s
  obtain ⟨hd, s⟩ := sees_later.mp s
  exact (h q l _ s).imp (fun t => sees_later.mpr ⟨hd, t⟩) (fun t => sees_later.mpr ⟨hd, t⟩)

theorem sees_append {u v : View} {q l n : Nat} : Sees (u ++ v) q l n ↔ Sees u q l n ∨ Sees v q l n := by
  simp only [Sees, List.mem_append]
  constructor
  · rintro ⟨e, h | h, r⟩
    · exact .inl ⟨e, h, r⟩
    · exact .inr ⟨e, h, r⟩
  · rintro (⟨e, h, r⟩ | ⟨e, h, r⟩)
    · exact ⟨e, .inl h, r⟩
    · exact ⟨e, .inr h, r⟩

theorem append_le {u v w : View} : Le (u ++ v) w ↔ Le u w ∧ Le v w := by
  constructor
  · intro h
    exact ⟨fun q l n s => h q l n (sees_append.mpr (.inl s)),
           fun q l n s => h q l n (sees_append.mpr (.inr s))⟩
  · rintro ⟨a, b⟩ q l n s
    rcases sees_append.mp s with s | s
    · exact a q l n s
    · exact b q l n s

theorem append_mono {u u' v v' : View} (h : Le u u') (k : Le v v') : Le (u ++ v) (u' ++ v') :=
  have s := append_le.mp (Le.refl (u' ++ v'))
  append_le.mpr ⟨h.trans s.1, k.trans s.2⟩

/-- `Le` can be decided entry by entry. -/
def leb (w v : View) : Bool :=
  w.all fun e => v.any fun f => f.queue == e.queue && (f.label == e.label || f.label == 0) && decide (f.age ≤ e.age)

theorem leb_sound {w v : View} (h : leb w v = true) : Le w v := by
  rintro q l n ⟨e, he, h1, h2, h3⟩
  simp only [leb, List.all_eq_true, List.any_eq_true, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq,
    decide_eq_true_eq] at h
  obtain ⟨f, hf, ⟨q1, l1⟩, a1⟩ := h e he
  rcases l1 with l1 | l1
  · exact .inl ⟨f, hf, by omega, by omega, by omega⟩
  · exact .inr ⟨f, hf, by omega, l1, by omega⟩

/-! ### Ages form a semiring, as the grades of a graded type system must

`none` is "never seen". Combining two uses takes the smaller age, and a use inside a use adds them. -/

abbrev Age := Option Nat

namespace Age

def plus : Age → Age → Age
  | none, b => b
  | a, none => a
  | some a, some b => some (min a b)

def times : Age → Age → Age
  | some a, some b => some (a + b)
  | _, _ => none

/-- `a` allows no more than `b`. -/
def le : Age → Age → Prop
  | none, _ => True
  | some _, none => False
  | some a, some b => b ≤ a

theorem plus_comm (a b : Age) : plus a b = plus b a := by
  cases a <;> cases b <;> simp [plus, Nat.min_comm]
theorem plus_assoc (a b c : Age) : plus (plus a b) c = plus a (plus b c) := by
  cases a <;> cases b <;> cases c <;> simp [plus, Nat.min_assoc]
theorem plus_zero (a : Age) : plus a none = a := by cases a <;> rfl
theorem times_assoc (a b c : Age) : times (times a b) c = times a (times b c) := by
  cases a <;> cases b <;> cases c <;> simp [times, Nat.add_assoc]
theorem one_times (a : Age) : times (some 0) a = a := by cases a <;> simp [times]
theorem times_one (a : Age) : times a (some 0) = a := by cases a <;> simp [times]
theorem zero_times (a : Age) : times none a = none := by cases a <;> rfl
theorem times_zero (a : Age) : times a none = none := by cases a <;> rfl
theorem times_plus (a b c : Age) : times a (plus b c) = plus (times a b) (times a c) := by
  cases a <;> cases b <;> cases c <;> simp [plus, times] <;> omega
theorem plus_times (a b c : Age) : times (plus a b) c = plus (times a c) (times b c) := by
  cases a <;> cases b <;> cases c <;> simp [plus, times] <;> omega
theorem plus_mono {a b c d : Age} (h : le a b) (k : le c d) : le (plus a c) (plus b d) := by
  cases a <;> cases b <;> cases c <;> cases d <;> simp_all [plus, le] <;> omega
theorem times_mono {a b c d : Age} (h : le a b) (k : le c d) : le (times a c) (times b d) := by
  cases a <;> cases b <;> cases c <;> cases d <;> simp_all [times, le] <;> omega

end Age

/-! ### Programs -/

/-- Expressions of one step. `gap` is the answer of the code in the sketch's gap. -/
inductive Exp where
  | const (v : Int)
  | coin (i : Nat)
  | len (q : Nat)
  | atLeast (q k : Nat)
  | reg (r : Nat)
  | gap
  | op (f : Int → Int → Int) (a b : Exp)
  | sel (c a b : Exp)

abbrev Lengths := Nat → Nat
abbrev Regs := Nat → Int
/-- What the queues looked like when the program decided, the newest step first. -/
abbrev Hist := List Lengths

/-- The value of an expression, given the lengths, the old registers, the coins and the answer. -/
def eval (y : Lengths) (s : Regs) (c : Nat → Int) (a : Int) : Exp → Int
  | .const v => v
  | .coin i => c i
  | .len q => look 0 (y q)
  | .atLeast q k => look k (y q)
  | .reg r => s r
  | .gap => a
  | .op f e₁ e₂ => f (eval y s c a e₁) (eval y s c a e₂)
  | .sel b e₁ e₂ => if eval y s c a b = 0 then eval y s c a e₂ else eval y s c a e₁

/-- The typing rules. `Ω r` is the view of what is written to register `r`, and `g` that of the gap's
answer. Reading a register adds a step. -/
inductive Typed (Ω : Nat → View) (g : View) : Exp → View → Prop
  | const v w : Typed Ω g (.const v) w
  | coin i w : Typed Ω g (.coin i) w
  | len q : Typed Ω g (.len q) [⟨q, 0, 0⟩]
  | atLeast q k : Typed Ω g (.atLeast q k) [⟨q, k, 0⟩]
  | reg r : Typed Ω g (.reg r) (later 1 (Ω r))
  | gap : Typed Ω g .gap g
  | op f {a b u v} : Typed Ω g a u → Typed Ω g b v → Typed Ω g (.op f a b) (u ++ v)
  | sel {c a b t u v} : Typed Ω g c t → Typed Ω g a u → Typed Ω g b v → Typed Ω g (.sel c a b) (t ++ (u ++ v))
  | weaken {e u v} : Typed Ω g e u → Le u v → Typed Ω g e v

/-- The least view of an expression. -/
def infer (Ω : Nat → View) (g : View) : Exp → View
  | .const _ | .coin _ => []
  | .len q => [⟨q, 0, 0⟩]
  | .atLeast q k => [⟨q, k, 0⟩]
  | .reg r => later 1 (Ω r)
  | .gap => g
  | .op _ a b => infer Ω g a ++ infer Ω g b
  | .sel c a b => infer Ω g c ++ (infer Ω g a ++ infer Ω g b)

theorem nil_le (w : View) : Le [] w := by rintro q l n ⟨e, he, _⟩; cases he

/-- Inference finds a type, and it is the best one. -/
theorem typed_iff {Ω g e w} : Typed Ω g e w ↔ Le (infer Ω g e) w := by
  constructor
  · intro h
    induction h with
    | const | coin => exact nil_le _
    | len | atLeast | reg | gap => exact Le.refl _
    | op f _ _ ha hb => exact append_mono ha hb
    | sel _ _ _ hc ha hb => exact append_mono hc (append_mono ha hb)
    | weaken _ l ih => exact ih.trans l
  · intro h
    refine .weaken ?_ h
    induction e generalizing w with
    | const v => exact .const v _
    | coin i => exact .coin i _
    | len q => exact .len q
    | atLeast q k => exact .atLeast q k
    | reg r => exact .reg r
    | gap => exact .gap
    | op f a b ha hb => exact .op f (ha (Le.refl _)) (hb (Le.refl _))
    | sel c a b hc ha hb => exact .sel (hc (Le.refl _)) (ha (Le.refl _)) (hb (Le.refl _))

/-! ### A value depends only on what its view allows -/

/-- Two histories agree on what `w` allows, if `d` steps pass between seeing and acting. -/
def Agree (d : Nat) (w : View) (h h' : Hist) : Prop :=
  ∀ q l n, Sees w q l (n + d) → look l (h.getD n (fun _ => 0) q) = look l (h'.getD n (fun _ => 0) q)

theorem Agree.weaken {d w v h h'} (l : Le w v) (a : Agree d v h h') : Agree d w h h' := by
  intro q k n s
  rcases l q k _ s with s | s
  · exact a q k n s
  · have : h.getD n (fun _ => 0) q = h'.getD n (fun _ => 0) q := a q 0 n s
    rw [this]

/-- One step: the lengths matter only through labels of age 0, and a register only if the view
allows what was written to it. -/
theorem eval_eq {Ω g e w} (t : Typed Ω g e w) {y y' : Lengths} {s s' : Regs} {c : Nat → Int} {a a' : Int}
    (hy : ∀ q l, Sees w q l 0 → look l (y q) = look l (y' q))
    (hs : ∀ r, Le (later 1 (Ω r)) w → s r = s' r) (hg : Le g w → a = a') :
    eval y s c a e = eval y' s' c a' e := by
  have key := typed_iff.mp t
  clear t
  have hy' : ∀ q l, (Sees w q l 0 ∨ Sees w q 0 0) → look l (y q) = look l (y' q) := by
    rintro q l (h | h)
    · exact hy q l h
    · have : y q = y' q := hy q 0 h
      rw [this]
  induction e with
  | const | coin => rfl
  | len q =>
    have := hy' q 0 (key q 0 0 ⟨_, List.mem_singleton.mpr rfl, rfl, rfl, Nat.le_refl 0⟩)
    simp only [eval, this]
  | atLeast q k => simp only [eval, hy' q k (key q k 0 ⟨_, List.mem_singleton.mpr rfl, rfl, rfl, Nat.le_refl 0⟩)]
  | reg r => exact hs r key
  | gap => exact hg key
  | op f a b ha hb =>
    have k := append_le.mp key
    simp only [eval, ha k.1, hb k.2]
  | sel c a b hc ha hb =>
    have k := append_le.mp key
    have k2 := append_le.mp k.2
    simp only [eval, hc k.1, ha k2.1, hb k2.2]

/-- A program: how its registers start, and what is written to each of them in every step. The code
in the gap may read and write any register. -/
structure Prog where
  init : Regs
  upd : Nat → Exp

/-- The registers after the steps of a history. `C t` are the coins of step `t`. -/
def Prog.regs (P : Prog) (C : Nat → Nat → Int) : Hist → Regs
  | [] => P.init
  | y :: h => fun r => eval y (P.regs C h) (C h.length) 0 (P.upd r)

/-- The value of an expression in the newest step of a history. -/
def Prog.value (P : Prog) (C : Nat → Nat → Int) (e : Exp) : Hist → Int
  | [] => 0
  | y :: h => eval y (P.regs C h) (C h.length) 0 e

theorem agree_tail {w v : View} {y y' h h'} (a : Agree 0 w (y :: h) (y' :: h')) (l : Le (later 1 v) w) :
    Agree 0 v h h' := by
  intro q k n s
  have : Sees (later 1 v) q k (n + 1) := sees_later.mpr ⟨by omega, by simpa using s⟩
  exact Agree.weaken l a q k (n + 1) this

theorem regs_eq (P : Prog) (C) {Ω g} (wt : ∀ r, Typed Ω g (P.upd r) (Ω r)) :
    ∀ (h h' : Hist) r, h.length = h'.length → Agree 0 (Ω r) h h' → P.regs C h r = P.regs C h' r
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, l, _ | _ :: _, [], _, l, _ => by simp at l
  | y :: h, y' :: h', r, l, a => by
    have l' : h.length = h'.length := by simpa using l
    simp only [Prog.regs, l']
    exact eval_eq (wt r) (fun q k s => a q k 0 s)
      (fun r' k => regs_eq P C wt h h' r' l' (agree_tail a k)) (fun _ => rfl)

/-- **Soundness of the views.** In a well-typed program, two histories that agree on what the view of
an expression allows give it the same value. -/
theorem sound (P : Prog) (C) {Ω g e w} (wt : ∀ r, Typed Ω g (P.upd r) (Ω r)) (te : Typed Ω g e w) :
    ∀ {h h' : Hist}, h.length = h'.length → Agree 0 w h h' → P.value C e h = P.value C e h'
  | [], [], _, _ => rfl
  | [], _ :: _, l, _ | _ :: _, [], l, _ => by simp at l
  | y :: h, y' :: h', l, a => by
    have l' : h.length = h'.length := by simpa using l
    simp only [Prog.value, l']
    exact eval_eq te (fun q k s => a q k 0 s)
      (fun r k => regs_eq P C wt h h' r l' (agree_tail a k)) (fun _ => rfl)

/-! ### The switch

`X` are the states of the queues and of the traffic, `O` what can arrive in a step, and `M` what the
switch can send in a step. -/

/-- The expected value of `f`, for outcomes with their probabilities. -/
def mean {O : Type} : List (O × Rat) → (O → Rat) → Rat
  | [], _ => 0
  | (o, p) :: r, f => p * f o + mean r f

theorem mean_mono {O : Type} (r : List (O × Rat)) (f g : O → Rat)
    (hp : ∀ q ∈ r, 0 ≤ q.2) (h : ∀ q ∈ r, f q.1 ≤ g q.1) : mean r f ≤ mean r g := by
  induction r with
  | nil => simp [mean]
  | cons a r ih =>
    have h1 := Rat.mul_le_mul_of_nonneg_left (h a (by simp)) (hp a (by simp))
    have h2 := ih (fun q hq => hp q (by simp [hq])) (fun q hq => h q (by simp [hq]))
    simp only [mean]
    grind

theorem mean_shift {O : Type} (r : List (O × Rat)) (f : O → Rat) (a : Rat) :
    mean r (fun o => a + f o) = a * mean r (fun _ => 1) + mean r f := by
  induction r with
  | nil => simp [mean]; grind
  | cons b r ih => simp only [mean, ih]; grind

structure World (X O M : Type) where
  law : X → List (O × Rat)
  /-- The lengths after the arrivals of the step, before anything is sent. -/
  seen : X → O → Lengths
  next : X → O → M → X
  loss : X → O → M → Rat
  prob : ∀ x, (∀ q ∈ law x, 0 ≤ q.2) ∧ mean (law x) (fun _ => 1) = 1
  loss_nonneg : ∀ x o m, 0 ≤ loss x o m

/-- The part of a program that is fixed. From its registers, the lengths and the answer of the code in
the gap it finds what to send, and what to write. -/
structure Sketch (S M : Type) where
  send : S → Lengths → Int → M
  step : S → Lengths → Int → S

/-- The sketch looks at the queues only through its gap. -/
def Sketch.Blind {S M : Type} (K : Sketch S M) : Prop :=
  ∀ s y y' a, K.send s y a = K.send s y' a ∧ K.step s y a = K.step s y' a

variable {X O S M : Type}

/-- The decisions on their way, the oldest first: what is carried out if `m` is decided now. -/
def push : List M → M → M × List M
  | [], m => (m, [])
  | m₀ :: p, m => (m₀, p ++ [m])

/-- The expected loss in `k` steps. The code in the gap is given by its answers `φ`. The length of `p` is
the delay of the sends. -/
def run (W : World X O M) (K : Sketch S M) (φ : Hist → Int) : Nat → X → S → List M → Hist → Rat
  | 0, _, _, _, _ => 0
  | k + 1, x, s, p, h => mean (W.law x) fun o =>
      let y := W.seen x o
      let a := φ (y :: h)
      let q := push p (K.send s y a)
      W.loss x o q.1 + run W K φ k (W.next x o q.1) (K.step s y a) q.2 (y :: h)

/-- The answers `φ`, which act `d` steps late, see no more than `w` when they act. -/
def Respects (d : Nat) (w : View) (φ : Hist → Int) : Prop :=
  ∀ h h' : Hist, h.length = h'.length → Agree d w h h' → φ h = φ h'

/-- **Floor.** Whatever fills the gap, if it acts `d` steps late and then sees no more than `w`, the
expected loss in `k` steps is at least `k * g` minus a constant, from every start. -/
def Floor (W : World X O M) (K : Sketch S M) (d : Nat) (w : View) (g : Rat) : Prop :=
  ∃ B : Rat, 0 ≤ B ∧ ∀ φ, Respects d w φ → ∀ k x s p h, p.length = d → k * g - B ≤ run W K φ k x s p h

/-- The rule Carry over for the same delay. -/
theorem Floor.weaken {W : World X O M} {K : Sketch S M} {d : Nat} {w v : View} {g : Rat}
    (f : Floor W K d v g) (l : Le w v) : Floor W K d w g := by
  obtain ⟨B, hB, f⟩ := f
  exact ⟨B, hB, fun φ r => f φ fun h h' e a => r h h' e (a.weaken l)⟩

/-- If the answers `φ` are those of `ψ`, one step later, then the program with `φ` sends the same as the
one with `ψ` and one more step of delay. -/
theorem shift {W : World X O M} {K : Sketch S M} (b : K.Blind) {φ ψ : Hist → Int}
    (e : ∀ y h, φ (y :: h) = ψ h) : ∀ k x s p h y₀,
    run W K φ k x s p h = run W K ψ k x (K.step s y₀ (ψ h)) (p ++ [K.send s y₀ (ψ h)]) h := by
  intro k
  induction k with
  | zero => intros; rfl
  | succ k ih =>
    intro x s p h y₀
    simp only [run]
    congr 1
    funext o
    have e1 : K.send s (W.seen x o) (φ (W.seen x o :: h)) = K.send s y₀ (ψ h) := by rw [e]; exact (b ..).1
    have e2 : K.step s (W.seen x o) (φ (W.seen x o :: h)) = K.step s y₀ (ψ h) := by rw [e]; exact (b ..).2
    rw [e1, e2]
    cases p with
    | nil =>
      simp only [push, List.nil_append]
      rw [ih _ _ _ _ (W.seen x o)]
      rfl
    | cons m p =>
      simp only [push, List.cons_append]
      rw [ih _ _ _ _ (W.seen x o)]

/-- One step more: a floor also holds for programs that act later. -/
theorem Floor.later {W : World X O M} {K : Sketch S M} (b : K.Blind) {d : Nat} {w : View} {g : Rat}
    (f : Floor W K d w g) : Floor W K (d + 1) w g := by
  obtain ⟨B, hB, f⟩ := f
  refine ⟨max 0 (B + g), by grind, fun ψ r k x s p h hp => ?_⟩
  have rφ : Respects d w fun h => ψ h.tail := by
    intro h h' l a
    refine r _ _ (by simp [l]) fun q l n s => ?_
    have := a q l (n + 1) (by have : n + 1 + d = n + (d + 1) := by omega
                              rw [this]; exact s)
    cases h <;> cases h' <;> simp_all
  match p, hp with
  | m :: p, hp =>
    cases k with
    | zero => simp only [run]; grind
    | succ k =>
      have pr := W.prob x
      have key : ∀ o, (k * g - B) + 0 ≤ W.loss x o m + run W K ψ k (W.next x o m)
          (K.step s (W.seen x o) (ψ (W.seen x o :: h))) (p ++ [K.send s (W.seen x o) (ψ (W.seen x o :: h))])
          (W.seen x o :: h) := by
        intro o
        have a := f _ rφ k (W.next x o m) s p (W.seen x o :: h) (by simpa using hp)
        rw [shift (ψ := ψ) b (fun _ _ => rfl) k _ s p (W.seen x o :: h) (W.seen x o)] at a
        have := W.loss_nonneg x o m
        grind
      have m1 := mean_mono (W.law x) (fun _ => (k * g - B) + 0) (fun o => W.loss x o m +
          run W K ψ k (W.next x o m) (K.step s (W.seen x o) (ψ (W.seen x o :: h)))
            (p ++ [K.send s (W.seen x o) (ψ (W.seen x o :: h))]) (W.seen x o :: h)) pr.1 (fun q _ => key q.1)
      rw [mean_shift, pr.2] at m1
      have z : mean (W.law x) (fun _ => (0 : Rat)) = 0 := by
        generalize W.law x = r
        induction r with
        | nil => rfl
        | cons a r ih => simp only [mean, ih]; grind
      have : ((k + 1 : Nat) : Rat) = k + 1 := by simp
      simp only [run, push]
      grind

/-- One step less: a floor for programs that act later holds for one that acts earlier, if its view is as
old as the longer delay makes it. -/
theorem Floor.sooner {W : World X O M} {K : Sketch S M} (b : K.Blind) {d : Nat} {w : View} {g : Rat}
    (old : ∀ q l n, Sees w q l n → d + 1 ≤ n) (f : Floor W K (d + 1) w g) : Floor W K d w g := by
  obtain ⟨B, hB, f⟩ := f
  refine ⟨B, hB, fun φ r k x s p h hp => ?_⟩
  let y₀ : Lengths := fun _ => 0
  have e : ∀ y h, φ (y :: h) = (fun h => φ (y₀ :: h)) h := by
    intro y h
    refine r _ _ rfl fun q l n s => ?_
    cases n with
    | zero => have := old q l _ s; omega
    | succ n => rfl
  rw [shift (ψ := fun h => φ (y₀ :: h)) b e k x s p h y₀]
  refine f _ (fun h h' l a => r _ _ (by simp [l]) fun q l n s => ?_) k x _ _ h (by simp [hp])
  cases n with
  | zero => rfl
  | succ n => exact a q l n (by have : n + (d + 1) = n + 1 + d := by omega
                                rw [this]; exact s)

/-- **Carry over.** If the sketch is blind, a floor for the delay `d` and the view `w` holds for every
delay and every weaker view. `old` says that `w` allows nothing newer than `d` steps. -/
theorem carry {W : World X O M} {K : Sketch S M} (b : K.Blind) {d d' : Nat} {v w : View} {g : Rat}
    (old : ∀ q l n, Sees w q l n → d ≤ n) (f : Floor W K d w g) (l : Le v w) : Floor W K d' v g := by
  have up : ∀ i, Floor W K (d + i) w g := by
    intro i
    induction i with
    | zero => exact f
    | succ i ih => exact ih.later b
  have down : ∀ i, i ≤ d → Floor W K (d - i) w g := by
    intro i
    induction i with
    | zero => intro _; exact f
    | succ i ih =>
      intro hi
      have e : d - i = d - (i + 1) + 1 := by omega
      have f' := ih (by omega)
      rw [e] at f'
      exact f'.sooner b fun q l n s => by have := old q l n s; omega
  refine Floor.weaken ?_ l
  by_cases c : d ≤ d'
  · have := up (d' - d); rwa [show d + (d' - d) = d' by omega] at this
  · have := down (d - d') (by omega); rwa [show d - (d - d') = d' by omega] at this

/-! ### Where a floor comes from -/

/-- If a bounded function rises by at least `g` minus the loss in every state, whatever the answers are,
`g` is a floor. `certsyn` finds `F` by value iteration and checks this inequality. -/
theorem floor_of {W : World X O M} {K : Sketch S M} {d : Nat} {g low top : Rat} (F : X → S → List M → Rat)
    (hlow : ∀ x s p, low ≤ F x s p) (htop : ∀ x s p, F x s p ≤ top)
    (h : ∀ x s p, p.length = d → ∀ α : O → Int, g + F x s p ≤ mean (W.law x) fun o =>
      let q := push p (K.send s (W.seen x o) (α o))
      W.loss x o q.1 + F (W.next x o q.1) (K.step s (W.seen x o) (α o)) q.2) (w : View) :
    Floor W K d w g := by
  refine ⟨max 0 (top - low), by grind, fun φ _ k => ?_⟩
  have key : ∀ x s p h, p.length = d → k * g + F x s p - top ≤ run W K φ k x s p h := by
    induction k with
    | zero => intro x s p _ _; have := htop x s p; simp only [run]; grind
    | succ k ih =>
      intro x s p hh hp
      have a := h x s p hp fun o => φ (W.seen x o :: hh)
      have pr := W.prob x
      have b := mean_mono (W.law x)
        (fun o => (k * g - top) + (W.loss x o (push p (K.send s (W.seen x o) (φ (W.seen x o :: hh)))).1 +
          F (W.next x o (push p (K.send s (W.seen x o) (φ (W.seen x o :: hh)))).1)
            (K.step s (W.seen x o) (φ (W.seen x o :: hh))) (push p (K.send s (W.seen x o) (φ (W.seen x o :: hh)))).2))
        (fun o => W.loss x o (push p (K.send s (W.seen x o) (φ (W.seen x o :: hh)))).1 +
          run W K φ k (W.next x o (push p (K.send s (W.seen x o) (φ (W.seen x o :: hh)))).1)
            (K.step s (W.seen x o) (φ (W.seen x o :: hh))) (push p (K.send s (W.seen x o) (φ (W.seen x o :: hh)))).2
            (W.seen x o :: hh)) pr.1 (fun q _ => by
          have l : (push p (K.send s (W.seen x q.1) (φ (W.seen x q.1 :: hh)))).2.length = d := by
            cases p <;> simp_all [push]
          have := ih (W.next x q.1 (push p (K.send s (W.seen x q.1) (φ (W.seen x q.1 :: hh)))).1)
            (K.step s (W.seen x q.1) (φ (W.seen x q.1 :: hh)))
            (push p (K.send s (W.seen x q.1) (φ (W.seen x q.1 :: hh)))).2 (W.seen x q.1 :: hh) l
          grind)
      rw [mean_shift, pr.2] at b
      have : ((k + 1 : Nat) : Rat) = k + 1 := by simp
      simp only [run]
      grind
  intro x s p hh hp
  have := key x s p hh hp
  have := hlow x s p
  grind

/-! ### Rejecting a type -/

/-- The answers of a well-typed program see no more than the type says. -/
theorem respects (P : Prog) (C) {Ω : Nat → View} {e : Exp} {v w : View} {d : Nat}
    (wt : ∀ r, Typed Ω [] (P.upd r) (Ω r)) (te : Typed Ω [] e v) (l : Le (later d v) w) :
    Respects d w (P.value C e) := by
  intro h h' e a
  refine sound P C wt te e fun q k n s => ?_
  exact Agree.weaken l a q k n (sees_later.mpr ⟨by omega, by simpa using s⟩)

/-- **Reject.** Take a floor `g` for the delay `d` and the view `w`, and a loss limit below it. From some
length `N` on, every run of every program whose answer has a type within `w` is over the limit. `N` does
not depend on the program or on its coins. -/
theorem reject {W : World X O M} {K : Sketch S M} {d : Nat} {w : View} {g limit : Rat}
    (f : Floor W K d w g) (over : limit < g) :
    ∃ N : Nat, ∀ (P : Prog) (C) {Ω : Nat → View} {e : Exp} {v : View},
      (∀ r, Typed Ω [] (P.upd r) (Ω r)) → Typed Ω [] e v → Le (Observation.later d v) w →
      ∀ k ≥ N, ∀ x s p h, p.length = d → k * limit < run W K (P.value C e) k x s p h := by
  obtain ⟨B, hB, f⟩ := f
  obtain ⟨N, hN⟩ : ∃ N : Nat, B < N * (g - limit) := by
    have pos : 0 < g - limit := by grind
    refine ⟨(B / (g - limit)).ceil.toNat + 1, ?_⟩
    have h1 : B / (g - limit) ≤ ((B / (g - limit)).ceil.toNat : Rat) := by
      have c := Rat.le_ceil (x := B / (g - limit))
      have t : ((B / (g - limit)).ceil : Rat) ≤ (((B / (g - limit)).ceil.toNat : Int) : Rat) := by
        exact_mod_cast Int.self_le_toNat _
      calc _ ≤ _ := c
        _ ≤ _ := t
        _ = _ := Rat.intCast_natCast _
    have h2 := Rat.mul_le_mul_of_nonneg_right h1 (Rat.le_of_lt pos)
    have h3 : B / (g - limit) * (g - limit) = B := Rat.div_mul_cancel (by grind)
    have h4 : (((B / (g - limit)).ceil.toNat + 1 : Nat) : Rat) = ((B / (g - limit)).ceil.toNat : Rat) + 1 := by simp
    grind
  refine ⟨N, fun P C {Ω e v} wt te l k hk x s p h hp => ?_⟩
  have a := f _ (respects P C wt te l) k x s p h hp
  have b : (N : Rat) * (g - limit) ≤ k * (g - limit) :=
    Rat.mul_le_mul_of_nonneg_right (by exact_mod_cast hk) (by grind)
  grind

/-! ### The program that runs is the one `run` speaks about

`run` takes the answers of the gap from outside and keeps only the sketch's registers. The program
itself has one set of registers, in which the code of the gap can read everything. -/

/-- A sketch as code: which registers are its own, what it writes to them, and what it sends. -/
structure Code where
  own : Nat → Bool
  init : Regs
  upd : Nat → Exp
  send : List Exp

/-- An expression that reads only the sketch's own registers, and no coins. -/
def Plain (own : Nat → Bool) : Exp → Prop
  | .const _ | .len _ | .atLeast _ _ | .gap => True
  | .coin _ => False
  | .reg r => own r = true
  | .op _ a b => Plain own a ∧ Plain own b
  | .sel c a b => Plain own c ∧ Plain own a ∧ Plain own b

/-- The code with the answer `e` in the gap. -/
def fill (e : Exp) : Exp → Exp
  | .gap => e
  | .op f a b => .op f (fill e a) (fill e b)
  | .sel c a b => .sel (fill e c) (fill e a) (fill e b)
  | x => x

/-- The sketch's part of the registers. -/
def Code.part (K : Code) (s : Regs) : Regs := fun r => if K.own r then s r else 0

def Code.sketch (K : Code) : Sketch Regs (List Int) where
  send s y a := K.send.map (eval y s (fun _ => 0) a)
  step s y a := K.part fun r => eval y s (fun _ => 0) a (K.upd r)

structure Code.Ok (K : Code) : Prop where
  upd : ∀ r, K.own r = true → Plain K.own (K.upd r)
  send : ∀ e ∈ K.send, Plain K.own e

/-- The whole program: the sketch with `e` in its gap, and the registers that `e` uses besides. -/
def Code.prog (K : Code) (e : Exp) (more : Nat → Exp) (init : Regs) : Prog where
  init r := if K.own r then K.init r else init r
  upd r := if K.own r then fill e (K.upd r) else more r

theorem eval_fill (K : Code) (y s c e) : ∀ E, Plain K.own E →
    eval y s c 0 (fill e E) = eval y (K.part s) (fun _ => 0) (eval y s c 0 e) E
  | .const _, _ | .len _, _ | .atLeast _ _, _ | .gap, _ => rfl
  | .coin _, h => h.elim
  | .reg r, h => by have h : K.own r = true := h; simp [fill, eval, Code.part, h]
  | .op _ a b, h => by simp only [fill, eval, eval_fill K y s c e a h.1, eval_fill K y s c e b h.2]
  | .sel b a₁ a₂, h => by
    simp only [fill, eval, eval_fill K y s c e b h.1, eval_fill K y s c e a₁ h.2.1, eval_fill K y s c e a₂ h.2.2]

/-- The expected loss of the program as it runs: registers `s`, sends on their way `p`, step `t`. -/
def exec (W : World X O (List Int)) (P : Prog) (send : List Exp) (C : Nat → Nat → Int) :
    Nat → X → Regs → List (List Int) → Nat → Rat
  | 0, _, _, _, _ => 0
  | k + 1, x, s, p, t => mean (W.law x) fun o =>
      let y := W.seen x o
      let q := push p (send.map (eval y s (C t) 0))
      W.loss x o q.1 + exec W P send C k (W.next x o q.1) (fun r => eval y s (C t) 0 (P.upd r)) q.2 (t + 1)

/-- **Adequacy.** The program loses what `run` says for the sketch and the answers of `e`. -/
theorem exec_eq (W : World X O (List Int)) (K : Code) (ok : K.Ok) (e : Exp) (more init C) :
    ∀ k x p h, exec W (K.prog e more init) (K.send.map (fill e)) C k x
        ((K.prog e more init).regs C h) p h.length =
      run W K.sketch ((K.prog e more init).value C e) k x (K.part ((K.prog e more init).regs C h)) p h := by
  intro k
  induction k with
  | zero => intros; rfl
  | succ k ih =>
    intro x p h
    simp only [exec, run]
    congr 1
    funext o
    have e1 : (K.send.map (fill e)).map (eval (W.seen x o) ((K.prog e more init).regs C h) (C h.length) 0) =
        K.sketch.send (K.part ((K.prog e more init).regs C h)) (W.seen x o)
          ((K.prog e more init).value C e (W.seen x o :: h)) := by
      simp only [List.map_map, Code.sketch, Prog.value]
      exact List.map_congr_left fun E hE => eval_fill K _ _ _ e E (ok.send E hE)
    have e2 : K.part ((K.prog e more init).regs C (W.seen x o :: h)) =
        K.sketch.step (K.part ((K.prog e more init).regs C h)) (W.seen x o)
          ((K.prog e more init).value C e (W.seen x o :: h)) := by
      funext r
      simp only [Code.sketch, Code.part, Prog.value, Prog.regs]
      by_cases c : K.own r = true
      · simp only [c, ite_true, Code.prog]
        exact eval_fill K _ _ _ e (K.upd r) (ok.upd r c)
      · simp [c]
    rw [e1, ← e2]
    exact congrArg _ (ih _ _ (W.seen x o :: h))

/-- The checker's test for a blind sketch: with an answer that sees nothing, all it writes and sends
sees nothing. -/
theorem blind_of (K : Code) (hu : ∀ r, K.own r = true → Typed (fun _ => []) [] (K.upd r) [])
    (hs : ∀ e ∈ K.send, Typed (fun _ => []) [] e []) : K.sketch.Blind := by
  have no : ∀ q l, ¬ Sees [] q l 0 := by rintro q l ⟨e, he, _⟩; cases he
  intro s y y' a
  constructor
  · exact List.map_congr_left fun e he =>
      eval_eq (hs e he) (fun q l h => (no q l h).elim) (fun _ _ => rfl) (fun _ => rfl)
  · funext r
    simp only [Code.sketch, Code.part]
    by_cases c : K.own r = true
    · simp only [c, ite_true]
      exact eval_eq (hu r c) (fun q l h => (no q l h).elim) (fun _ _ => rfl) (fun _ => rfl)
    · simp [c]

/-- **Reject, for the program that runs.** With a floor for the sketch above the limit, every program that
completes the sketch, is well typed and has an answer within the floor's view goes over the limit in
every long enough run. -/
theorem reject_program {W : World X O (List Int)} (K : Code) (ok : K.Ok) {d : Nat} {w : View}
    {g limit : Rat} (f : Floor W K.sketch d w g) (over : limit < g) :
    ∃ N : Nat, ∀ (e : Exp) (more init C) {Ω : Nat → View} {v : View},
      (∀ r, Typed Ω [] ((K.prog e more init).upd r) (Ω r)) → Typed Ω [] e v →
      Le (Observation.later d v) w → ∀ k ≥ N, ∀ x p, p.length = d →
      k * limit < exec W (K.prog e more init) (K.send.map (fill e)) C k x (K.prog e more init).init p 0 := by
  obtain ⟨N, h⟩ := reject f over
  refine ⟨N, fun e more init C {Ω v} wt te l k hk x p hp => ?_⟩
  have := exec_eq W K ok e more init C k x p []
  simp only [Prog.regs, List.length_nil] at this
  rw [this]
  exact h (K.prog e more init) C wt te l k hk x _ p [] hp

/-! ### Stages

`p` stages take as long as one step. Pass `t` of the pipeline makes the decision of step `t`, and is in
stage `i` during slot `t * p + i`. -/

/-- A read of the length memory. An address that was computed before may choose the queue. -/
inductive Fetch : Exp → Prop
  | len q : Fetch (.len q)
  | pick {c a b} : Fetch a → Fetch b → Fetch (.sel c a b)

/-- When a value is ready. The length memory is in stage `m`, and register `r` in stage `ρ r`. `free` are the
operations that cost nothing, such as negating a bit. -/
inductive Ready (m : Nat) (ρ : Nat → Nat) (free : (Int → Int → Int) → Prop) : Exp → Nat → Prop
  | const v : Ready m ρ free (.const v) 0
  | coin i : Ready m ρ free (.coin i) 0
  | flag q : Ready m ρ free (.atLeast q 1) 0
  | len q : Ready m ρ free (.len q) m
  | pick {c a b i} : Fetch a → Fetch b → Ready m ρ free c i → i < m → Ready m ρ free a m → Ready m ρ free b m →
      Ready m ρ free (.sel c a b) m
  | atLeast q k : Ready m ρ free (.atLeast q k) (m + 1)
  | reg r : Ready m ρ free (.reg r) (ρ r)
  | wire {f a v i} : free f → Ready m ρ free a i → Ready m ρ free (.op f a (.const v)) i
  | op {f a b i} : Ready m ρ free a i → Ready m ρ free b i → Ready m ρ free (.op f a b) (i + 1)
  | sel {c a b i} : Ready m ρ free c i → Ready m ρ free a i → Ready m ρ free b i →
      Ready m ρ free (.sel c a b) (i + 1)
  | wait {e i j} : Ready m ρ free e i → i ≤ j → Ready m ρ free e j

/-- What the stage `s` of a register can write: it uses values that were ready before, the old values of the
registers in the same stage, and a chain of operations between them. -/
inductive Update (m : Nat) (ρ : Nat → Nat) (free : (Int → Int → Int) → Prop) (s : Nat) : Exp → Prop
  | before {e i} : Ready m ρ free e i → i < s → Update m ρ free s e
  | old r : ρ r = s → Update m ρ free s (.reg r)
  | op {f a b} : Update m ρ free s a → Update m ρ free s b → Update m ρ free s (.op f a b)
  | sel {c a b} : Update m ρ free s c → Update m ρ free s a → Update m ρ free s b → Update m ρ free s (.sel c a b)

/- The machine. `Done e t T`: it can have the value of `e` in pass `t` by the end of slot `T`. An operation uses
values from earlier slots only. A register is read and written in its own stage, and a pass reads what the
pass before it wrote. -/
mutual
inductive Done (m : Nat) (ρ : Nat → Nat) (free : (Int → Int → Int) → Prop) (p : Nat) (u : Nat → Exp) :
    Exp → Nat → Nat → Prop
  | const v t : Done m ρ free p u (.const v) t (t * p)
  | coin i t : Done m ρ free p u (.coin i) t (t * p)
  | flag q t : Done m ρ free p u (.atLeast q 1) t (t * p)
  | len q t : Done m ρ free p u (.len q) t (t * p + m)
  | pick {c a b t T} : Fetch a → Fetch b → Done m ρ free p u c t T → T < t * p + m → Done m ρ free p u a t (t * p + m) →
      Done m ρ free p u b t (t * p + m) → Done m ρ free p u (.sel c a b) t (t * p + m)
  | atLeast {q k t T} : Done m ρ free p u (.len q) t T → Done m ρ free p u (.atLeast q k) t (T + 1)
  | first r : Done m ρ free p u (.reg r) 0 (0 * p + ρ r)
  | reg {r t T} : Wrote m ρ free p u (u r) t (t * p + ρ r) → t * p + ρ r < T → T = (t + 1) * p + ρ r →
      Done m ρ free p u (.reg r) (t + 1) T
  | wire {f a v t T} : free f → Done m ρ free p u a t T → Done m ρ free p u (.op f a (.const v)) t T
  | op {f a b t T} : Done m ρ free p u a t T → Done m ρ free p u b t T → Done m ρ free p u (.op f a b) t (T + 1)
  | sel {c a b t T} : Done m ρ free p u c t T → Done m ρ free p u a t T → Done m ρ free p u b t T →
      Done m ρ free p u (.sel c a b) t (T + 1)
  | keep {e t T T'} : Done m ρ free p u e t T → T ≤ T' → Done m ρ free p u e t T'
/-- What the stage of a register can compute during slot `T` of pass `t`. -/
inductive Wrote (m : Nat) (ρ : Nat → Nat) (free : (Int → Int → Int) → Prop) (p : Nat) (u : Nat → Exp) :
    Exp → Nat → Nat → Prop
  | before {e t T T'} : Done m ρ free p u e t T → T < T' → Wrote m ρ free p u e t T'
  | old {r t} : Done m ρ free p u (.reg r) t (t * p + ρ r) → Wrote m ρ free p u (.reg r) t (t * p + ρ r)
  | op {f a b t T} : Wrote m ρ free p u a t T → Wrote m ρ free p u b t T → Wrote m ρ free p u (.op f a b) t T
  | sel {c a b t T} : Wrote m ρ free p u c t T → Wrote m ρ free p u a t T → Wrote m ρ free p u b t T →
      Wrote m ρ free p u (.sel c a b) t T
end

section
variable {m : Nat} {ρ : Nat → Nat} {free : (Int → Int → Int) → Prop} {p : Nat} {u : Nat → Exp}

theorem done_of_ready {t : Nat} (regs : ∀ r, Done m ρ free p u (.reg r) t (t * p + ρ r)) {e k}
    (h : Ready m ρ free e k) : Done m ρ free p u e t (t * p + k) := by
  induction h with
  | const v => exact .const v t
  | coin i => exact .coin i t
  | flag q => exact .flag q t
  | len q => exact .len q t
  | pick f g _ l _ _ hc ha hb => exact .pick f g hc (by omega) ha hb
  | atLeast q k => exact .atLeast (.len q t)
  | reg r => exact regs r
  | wire f _ ih => exact .wire f ih
  | op _ _ ha hb => exact .op ha hb
  | sel _ _ _ hc ha hb => exact .sel hc ha hb
  | wait _ l ih => exact .keep ih (by omega)

theorem wrote_of_update {t s : Nat} (regs : ∀ r, Done m ρ free p u (.reg r) t (t * p + ρ r)) {e}
    (h : Update m ρ free s e) : Wrote m ρ free p u e t (t * p + s) := by
  induction h with
  | before r l => exact .before (done_of_ready regs r) (by omega)
  | old r e => subst e; exact .old (regs r)
  | op _ _ ha hb => exact .op ha hb
  | sel _ _ _ hc ha hb => exact .sel hc ha hb

/-- **On time.** If every register can be updated in its stage, a decision that is ready after stage `k` is
there, in every pass `t`, when the sends of step `t + d` are made, provided `k ≤ (d + 1) * p`. -/
theorem on_time (hp : 0 < p) (up : ∀ r, Update m ρ free (ρ r) (u r)) {e k d} (h : Ready m ρ free e k)
    (hk : k ≤ (d + 1) * p) (t : Nat) : Done m ρ free p u e t ((t + d + 1) * p) := by
  have regs : ∀ t r, Done m ρ free p u (.reg r) t (t * p + ρ r) := by
    intro t
    induction t with
    | zero => exact fun r => .first r
    | succ t ih =>
      intro r
      refine .reg (wrote_of_update ih (up r)) ?_ rfl
      have : (t + 1) * p = t * p + p := by simp [Nat.add_mul]
      omega
  refine .keep (done_of_ready (regs t) h) ?_
  have : (t + d + 1) * p = t * p + (d + 1) * p := by simp [Nat.add_mul, Nat.add_assoc]
  omega
end

/-! ### A checker for programs that certsyn writes down

The file holds the register updates, the view of each register, the decisions with their delays, and the
declared view of the sends. `File.ok` is the check, and `File.sound` says what it proves. -/

structure File where
  upd : Array Exp
  views : Array View
  sends : List (Nat × Exp)
  sees : View

namespace File

def update (d : File) (r : Nat) : Exp := d.upd.getD r (.const 0)
def written (d : File) (r : Nat) : View := d.views.getD r []

def ok (d : File) : Bool :=
  (List.range d.upd.size).all (fun r => leb (infer d.written [] (d.update r)) (d.written r)) &&
    d.sends.all fun s => leb (later s.1 (infer d.written [] s.2)) d.sees

theorem sound (d : File) (h : d.ok = true) :
    (∀ r, Typed d.written [] (d.update r) (d.written r)) ∧
      ∀ s ∈ d.sends, ∃ v, Typed d.written [] s.2 v ∧ Le (later s.1 v) d.sees := by
  simp only [ok, Bool.and_eq_true, List.all_eq_true, List.mem_range] at h
  refine ⟨fun r => typed_iff.mpr ?_, fun s hs => ⟨_, typed_iff.mpr (Le.refl _), leb_sound (h.2 s hs)⟩⟩
  by_cases c : r < d.upd.size
  · exact leb_sound (h.1 r c)
  · have : d.update r = .const 0 := by simp [update, Array.getD, c]
    rw [this]
    exact nil_le _

/-- With the program's registers, coins and history: a decision depends only on what the declared view
allows at the moment when it is carried out. -/
theorem depends (d : File) (h : d.ok = true) (init : Regs) (C) : ∀ s ∈ d.sends,
    Respects s.1 d.sees (Prog.value ⟨init, d.update⟩ C s.2) := by
  intro s hs
  obtain ⟨v, t, l⟩ := (d.sound h).2 s hs
  exact respects ⟨init, d.update⟩ C (d.sound h).1 t l

end File

/-- The operations, by number. Conditions are 0 or 1. -/
def operation : Nat → Int → Int → Int
  | 0, a, b => a + b
  | 1, a, b => a - b
  | 2, a, b => a * b
  | 3, a, b => min a b
  | 4, a, b => max a b
  | 5, a, b => if a < b then 1 else 0
  | 6, a, b => if a ≤ b then 1 else 0
  | 7, a, b => if a = b then 1 else 0
  | _, a, b => if a ≠ 0 ∧ b ≠ 0 then 1 else 0

abbrev Read := StateT (List Int) (Except String)

def int : Read Int := do
  match ← get with
  | v :: r => set r; pure v
  | [] => throw "the file ends too early"

def nat : Read Nat := do
  let v ← int
  if v < 0 then throw "a negative number where none is allowed" else pure v.toNat

partial def exp : Read Exp := do
  match ← nat with
  | 0 => pure (.const (← int))
  | 1 => pure (.coin (← nat))
  | 2 => pure (.len (← nat))
  | 3 => pure (.atLeast (← nat) (← nat))
  | 4 => pure (.reg (← nat))
  | 5 => pure (.op (operation (← nat)) (← exp) (← exp))
  | 6 => pure (.sel (← exp) (← exp) (← exp))
  | _ => throw "an unknown expression"

def view : Read View := do
  (List.range (← nat)).mapM fun _ => do pure ⟨← nat, ← nat, ← nat⟩

def file : Read File := do
  let regs ← (List.range (← nat)).mapM fun _ => do pure ((← exp), (← view))
  let sends ← (List.range (← nat)).mapM fun _ => do pure ((← nat), (← exp))
  pure ⟨(regs.map (·.1)).toArray, (regs.map (·.2)).toArray, sends, ← view⟩

end Certsyn.Observation

open Certsyn.Observation in
def main (args : List String) : IO UInt32 := do
  let mut bad : UInt32 := 0
  for path in args do
    let words := ((← IO.FS.readFile path).split Char.isWhitespace).toList.filterMap fun w => w.toString.toInt?
    match file.run words with
    | .error e => IO.eprintln s!"{path}: {e}"; return 2
    | .ok (d, rest) =>
      if ¬ rest.isEmpty then IO.eprintln s!"{path}: the file is too long"; return 2
      IO.println s!"{if d.ok then "accepted" else "REJECTED"} {path}"
      if ¬ d.ok then bad := 1
  return bad

#print axioms Certsyn.Observation.reject_program
#print axioms Certsyn.Observation.carry
#print axioms Certsyn.Observation.floor_of
#print axioms Certsyn.Observation.on_time
#print axioms Certsyn.Observation.File.depends
