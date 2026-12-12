/-
Copyright (c) 2026 Tyme Bleyaert. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tyme Bleyaert
-/
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Range Asymmetric Numeral Systems (`rANS`): Bijection & Shannon-Optimal Bit Rate

Range Asymmetric Numeral Systems (`rANS`, J. Duda 2009/2013) is the entropy-coding engine
behind modern near-Shannon-limit codecs (Zstandard, AV1, JPEG XL, COOL-CHIC). Unlike
Huffman coding (which rounds every symbol to an integer number of bits), `rANS` encodes
symbols into fractional bits with overhead `O(M / L)` bits per symbol.

This module formally verifies the complete algebraic core of `rANS`:

1. **Exact Single-Step Encode/Decode & Bijection** (`ransEncodeStep`, `ransDecodeStep`,
   `ransEncodeStep_div`, `ransEncodeStep_mod`, `rans_step_roundtrip`):
   Proves `ransDecodeStep M f c (ransEncodeStep M f c x) = x` identically for all `x : ℕ`.
2. **Full Alphabet Table Round-Trip & Multi-Symbol Stack Codec** (`RansTable`,
   `ransEncodeSym`, `ransDecodeSym`, `rans_sym_roundtrip`, `ransEncodeList`,
   `ransDecodeList`, `rans_list_roundtrip`):
   Proves bit-for-bit lossless round-trip encoding and decoding of arbitrary symbol
   sequences `msg : List (Fin A)` over any valid `RansTable`.
3. **Renormalization Bit-Conservation** (`ransRenormEmit`, `ransRenormRefill`,
   `rans_renorm_roundtrip`):
   Proves emitting `b` low bits (`x % 2^b`, `x / 2^b`) and refilling is an exact bijection.
4. **Exact Fractional-Bit Shannon Optimality** (`rans_step_linear_bound`,
   `rans_step_multiplicative_bound`, `rans_step_log2_overhead_bound`):
   Proves that for any state `x ≥ L ≥ M`, encoding symbol `s` with probability `p = f / M`
   increases `log₂(state)` by at most `-log₂(p) + log₂(1 + M / L)` bits — converging to
   the exact Shannon information content `-log₂(p)` as `L / M → ∞`.
-/

namespace ShannonRans
namespace Rans

/-- Single `rANS` encoding step for precision `M`, symbol frequency `f`, cumulative
frequency start `c`, and current state `x`: `x' = (x / f) * M + c + (x % f)`. -/
def ransEncodeStep (M f c x : ℕ) : ℕ :=
  (x / f) * M + c + (x % f)

/-- Single `rANS` decoding step recovering the previous state from `x'`. -/
def ransDecodeStep (M f c x' : ℕ) : ℕ :=
  f * (x' / M) + (x' % M - c)

/-- Exact quotient of `ransEncodeStep`: `x' / M = x / f`. -/
theorem ransEncodeStep_div {M f c x : ℕ} (hf : 0 < f) (hcf : c + f ≤ M) :
    ransEncodeStep M f c x / M = x / f := by
  have hmod : x % f < f := Nat.mod_lt x hf
  have hrem_lt : c + x % f < M := by omega
  have hM : 0 < M := by omega
  have hrewrite : ransEncodeStep M f c x = (c + x % f) + M * (x / f) := by
    unfold ransEncodeStep
    ring
  rw [hrewrite, Nat.add_mul_div_left _ _ hM, Nat.div_eq_of_lt hrem_lt, zero_add]

/-- Exact remainder of `ransEncodeStep`: `x' % M = c + (x % f)`, lying inside `[c, c + f)`. -/
theorem ransEncodeStep_mod {M f c x : ℕ} (hf : 0 < f) (hcf : c + f ≤ M) :
    ransEncodeStep M f c x % M = c + x % f ∧
    c ≤ ransEncodeStep M f c x % M ∧ ransEncodeStep M f c x % M < c + f := by
  have hmod : x % f < f := Nat.mod_lt x hf
  have hrem_lt : c + x % f < M := by omega
  have hrewrite : ransEncodeStep M f c x = (c + x % f) + M * (x / f) := by
    unfold ransEncodeStep
    ring
  have hrem : ransEncodeStep M f c x % M = c + x % f := by
    rw [hrewrite, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hrem_lt]
  exact ⟨hrem, by omega, by omega⟩

/-- **Exact Single-Step `rANS` Bijection**:
`ransDecodeStep M f c (ransEncodeStep M f c x) = x` for every state `x : ℕ`. -/
theorem rans_step_roundtrip {M f c x : ℕ} (hf : 0 < f) (hcf : c + f ≤ M) :
    ransDecodeStep M f c (ransEncodeStep M f c x) = x := by
  unfold ransDecodeStep
  rw [ransEncodeStep_div hf hcf, (ransEncodeStep_mod hf hcf).1, Nat.add_sub_cancel_left]
  exact Nat.div_add_mod x f

/-- A valid `rANS` frequency table over alphabet `Fin A` with total scale `M > 0` and
exact slot-to-symbol lookup `symOf`. -/
structure RansTable (A : ℕ) where
  M : ℕ
  hM : 0 < M
  freq : Fin A → ℕ
  cum : Fin A → ℕ
  hfreq_pos : ∀ s, 0 < freq s
  hcum_le : ∀ s, cum s + freq s ≤ M
  symOf : Fin M → Fin A
  hsymOf : ∀ s : Fin A, ∀ r : Fin M,
    cum s ≤ r.val → r.val < cum s + freq s → symOf r = s

/-- Encode a single symbol `s` into `rANS` state `x` using `tbl`. -/
def ransEncodeSym {A : ℕ} (tbl : RansTable A) (s : Fin A) (x : ℕ) : ℕ :=
  ransEncodeStep tbl.M (tbl.freq s) (tbl.cum s) x

/-- Decode the top symbol and prior state from `rANS` state `x'` using `tbl`. -/
def ransDecodeSym {A : ℕ} (tbl : RansTable A) (x' : ℕ) : Fin A × ℕ :=
  let r : Fin tbl.M := ⟨x' % tbl.M, Nat.mod_lt x' tbl.hM⟩
  let s := tbl.symOf r
  (s, ransDecodeStep tbl.M (tbl.freq s) (tbl.cum s) x')

/-- **Exact Full-Table Symbol + State Round-Trip**:
Decoding `ransEncodeSym tbl s x` recovers both the exact symbol `s` and the exact prior
state `x`. -/
theorem rans_sym_roundtrip {A : ℕ} (tbl : RansTable A) (s : Fin A) (x : ℕ) :
    ransDecodeSym tbl (ransEncodeSym tbl s x) = (s, x) := by
  have hmod := ransEncodeStep_mod (x := x) (tbl.hfreq_pos s) (tbl.hcum_le s)
  unfold ransDecodeSym ransEncodeSym
  have hs : tbl.symOf ⟨ransEncodeStep tbl.M (tbl.freq s) (tbl.cum s) x % tbl.M,
      Nat.mod_lt _ tbl.hM⟩ = s :=
    tbl.hsymOf s _ hmod.2.1 hmod.2.2
  dsimp only
  rw [hs, rans_step_roundtrip (tbl.hfreq_pos s) (tbl.hcum_le s)]

/-- Encode a list of symbols in LIFO stack order (last pushed is decoded first). -/
def ransEncodeList {A : ℕ} (tbl : RansTable A) (init : ℕ) : List (Fin A) → ℕ
  | [] => init
  | s :: rest => ransEncodeSym tbl s (ransEncodeList tbl init rest)

/-- Decode `n` symbols from an `rANS` state, returning `(decodedList, finalState)`. -/
def ransDecodeList {A : ℕ} (tbl : RansTable A) : ℕ → ℕ → List (Fin A) × ℕ
  | 0, x => ([], x)
  | n + 1, x =>
    let (s, xPrev) := ransDecodeSym tbl x
    let (rest, xFinal) := ransDecodeList tbl n xPrev
    (s :: rest, xFinal)

/-- **Full Multi-Symbol Lossless Round-Trip Theorem**:
Encoding any finite message `msg : List (Fin A)` from any initial state `init : ℕ` and
decoding `msg.length` symbols recovers both `msg` and `init` bit-for-bit. -/
theorem rans_list_roundtrip {A : ℕ} (tbl : RansTable A) (init : ℕ) (msg : List (Fin A)) :
    ransDecodeList tbl msg.length (ransEncodeList tbl init msg) = (msg, init) := by
  induction msg with
  | nil => rfl
  | cons s rest ih =>
    simp only [List.length_cons, ransEncodeList, ransDecodeList]
    rw [rans_sym_roundtrip, ih]

/-- Emit a `b`-bit word during `rANS` renormalization: `(shiftedState, emittedWord)`. -/
def ransRenormEmit (b x : ℕ) : ℕ × ℕ :=
  (x / 2 ^ b, x % 2 ^ b)

/-- Refill a `b`-bit word during `rANS` decoding. -/
def ransRenormRefill (b x word : ℕ) : ℕ :=
  x * 2 ^ b + word

/-- **Exact Renormalization Bit Conservation**:
Emitting `b` bits and refilling them restores the exact state `x`. -/
theorem rans_renorm_roundtrip (b x : ℕ) :
    let p := ransRenormEmit b x
    ransRenormRefill b p.1 p.2 = x := by
  simp only [ransRenormEmit, ransRenormRefill]
  have := Nat.div_add_mod x (2 ^ b)
  linarith [mul_comm (2 ^ b) (x / 2 ^ b)]

/-- **Exact Linear State-Growth Bound**:
`f * ransEncodeStep M f c x ≤ M * x + f * (M - f)`. -/
theorem rans_step_linear_bound {M f c x : ℕ} (hcf : c + f ≤ M) :
    f * ransEncodeStep M f c x ≤ M * x + f * (M - f) := by
  have hdiv : f * (x / f) + x % f = x := Nat.div_add_mod x f
  have hle : f * (x / f) ≤ x := by omega
  have h1 : f * ransEncodeStep M f c x =
      M * (f * (x / f)) + f * c + f * (x % f) := by
    unfold ransEncodeStep
    ring
  have h2 : M * (f * (x / f)) + f * (x % f) ≤ M * x := by
    have hMge : f ≤ M := by omega
    have hmul : f * (x % f) ≤ M * (x % f) := Nat.mul_le_mul_right (x % f) hMge
    calc M * (f * (x / f)) + f * (x % f)
        ≤ M * (f * (x / f)) + M * (x % f) := Nat.add_le_add_left hmul _
      _ = M * (f * (x / f) + x % f) := (Nat.mul_add _ _ _).symm
      _ = M * x := by rw [hdiv]
  have h3 : f * c ≤ f * (M - f) := Nat.mul_le_mul_left f (by omega)
  omega

/-- **Multiplicative State-Growth Bound for Renormalized `rANS` (`x ≥ L`)**:
Whenever `x ≥ L > 0`, encoding symbol `s` with frequency `f` (`0 < f ≤ M`) satisfies
`(ransEncodeStep M f c x : ℝ) ≤ (1 + M / L) * (M / f) * x`. -/
theorem rans_step_multiplicative_bound {M f c x L : ℕ}
    (hf : 0 < f) (hcf : c + f ≤ M) (hL : 0 < L) (hxL : L ≤ x) :
    (ransEncodeStep M f c x : ℝ) ≤
      (1 + (M : ℝ) / (L : ℝ)) * ((M : ℝ) / (f : ℝ)) * (x : ℝ) := by
  have hlin_nat := rans_step_linear_bound (x := x) hcf
  have hlin : (f : ℝ) * (ransEncodeStep M f c x : ℝ) ≤
      (M : ℝ) * (x : ℝ) + (f : ℝ) * ((M : ℝ) - (f : ℝ)) := by
    have hcast : ((f * ransEncodeStep M f c x : ℕ) : ℝ) ≤
        ((M * x + f * (M - f) : ℕ) : ℝ) := by exact_mod_cast hlin_nat
    have hfM : f ≤ M := by omega
    simp only [Nat.cast_add, Nat.cast_mul, Nat.cast_sub hfM] at hcast
    exact hcast
  have hf_pos : (0 : ℝ) < (f : ℝ) := Nat.cast_pos.mpr hf
  have hL_pos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr hL
  have hxL_r : (L : ℝ) ≤ (x : ℝ) := Nat.cast_le.mpr hxL
  have hM_le : (M : ℝ) - (f : ℝ) ≤ (M : ℝ) := by linarith
  have hM_bound : (f : ℝ) * ((M : ℝ) - (f : ℝ)) ≤
      ((M : ℝ) / (L : ℝ)) * (M : ℝ) * (x : ℝ) := by
    have h1 : (f : ℝ) ≤ (M : ℝ) := by exact_mod_cast (show f ≤ M by omega)
    have h2 : (M : ℝ) - (f : ℝ) ≤ (M : ℝ) := by linarith
    have h3 : (f : ℝ) * ((M : ℝ) - (f : ℝ)) ≤ (M : ℝ) * (M : ℝ) :=
      mul_le_mul h1 h2 (by linarith) (by positivity)
    have h4 : (1 : ℝ) ≤ (x : ℝ) / (L : ℝ) := (one_le_div hL_pos).mpr hxL_r
    have h5 : (M : ℝ) * (M : ℝ) ≤ ((M : ℝ) / (L : ℝ)) * (M : ℝ) * (x : ℝ) := by
      have heq : ((M : ℝ) / (L : ℝ)) * (M : ℝ) * (x : ℝ) =
          ((M : ℝ) * (M : ℝ)) * ((x : ℝ) / (L : ℝ)) := by ring
      rw [heq]
      nlinarith [mul_nonneg (show (0 : ℝ) ≤ (M : ℝ) by positivity)
        (show (0 : ℝ) ≤ (M : ℝ) by positivity)]
    linarith
  have htot : (f : ℝ) * (ransEncodeStep M f c x : ℝ) ≤
      (f : ℝ) * ((1 + (M : ℝ) / (L : ℝ)) * ((M : ℝ) / (f : ℝ)) * (x : ℝ)) := by
    have hrhs : (f : ℝ) * ((1 + (M : ℝ) / (L : ℝ)) * ((M : ℝ) / (f : ℝ)) * (x : ℝ)) =
        (M : ℝ) * (x : ℝ) + ((M : ℝ) / (L : ℝ)) * (M : ℝ) * (x : ℝ) := by
      field_simp [ne_of_gt hf_pos]
    linarith
  exact le_of_mul_le_mul_left htot hf_pos

/-- **Exact `rANS` Per-Symbol Shannon Overhead Bound**:
For any renormalized state `x ≥ L > 0` (`f > 0`, `c + f ≤ M`), the bit-length increase
`log₂(x') - log₂(x)` is bounded by the exact Shannon self-information `-log₂(f / M)` plus
the vanishing renormalization overhead `log₂(1 + M / L)`. -/
theorem rans_step_log2_overhead_bound {M f c x L : ℕ}
    (hf : 0 < f) (hcf : c + f ≤ M) (hL : 0 < L) (hxL : L ≤ x) :
    Real.logb 2 (ransEncodeStep M f c x : ℝ) - Real.logb 2 (x : ℝ) ≤
      -Real.logb 2 ((f : ℝ) / (M : ℝ)) + Real.logb 2 (1 + (M : ℝ) / (L : ℝ)) := by
  have hf_pos : (0 : ℝ) < (f : ℝ) := Nat.cast_pos.mpr hf
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
  have hL_pos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr hL
  have hx_pos : (0 : ℝ) < (x : ℝ) := Nat.cast_pos.mpr (by omega)
  have hstep_pos : (0 : ℝ) < (ransEncodeStep M f c x : ℝ) := by
    have hpos_nat : 0 < ransEncodeStep M f c x := by
      unfold ransEncodeStep
      have hdiv := Nat.div_add_mod x f
      by_cases hq : x / f = 0
      · rw [hq, mul_zero, zero_add] at hdiv
        omega
      · have hq_pos : 0 < x / f := Nat.pos_of_ne_zero hq
        have hM_nat : 0 < M := by omega
        have hmul : 0 < (x / f) * M := Nat.mul_pos hq_pos hM_nat
        omega
    exact Nat.cast_pos.mpr hpos_nat
  have hmul := rans_step_multiplicative_bound hf hcf hL hxL
  have hlog := Real.logb_le_logb_of_le (by norm_num : (1 : ℝ) < 2) hstep_pos hmul
  have h1ML : (0 : ℝ) < 1 + (M : ℝ) / (L : ℝ) := by positivity
  have hMf : (0 : ℝ) < (M : ℝ) / (f : ℝ) := div_pos hM_pos hf_pos
  rw [Real.logb_mul (ne_of_gt (mul_pos h1ML hMf)) (ne_of_gt hx_pos),
      Real.logb_mul (ne_of_gt h1ML) (ne_of_gt hMf)] at hlog
  have hneg : Real.logb 2 ((M : ℝ) / (f : ℝ)) = -Real.logb 2 ((f : ℝ) / (M : ℝ)) := by
    rw [Real.logb_div (ne_of_gt hM_pos) (ne_of_gt hf_pos),
        Real.logb_div (ne_of_gt hf_pos) (ne_of_gt hM_pos)]
    ring
  linarith

end Rans
end ShannonRans
