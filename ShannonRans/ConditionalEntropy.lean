/-
Copyright (c) 2026 Tyme Bleyaert. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tyme Bleyaert
-/
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Prod
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Conditional Entropy, Mutual Information, and Shared-Prior Compression

This module formalizes the exact information-theoretic reason why context modeling
(Order-`k` / adaptive `rANS`) and shared decoders/priors can dramatically beat single-symbol
entropy without violating Shannon's laws:

1. **Shannon Entropy & Gibbs' KL-Divergence Non-Negativity** (`shannonEntropy`,
   `klDivergence_nonneg`):
   Proves `D_KL(p ‖ q) = ∑ pᵢ log₂(pᵢ / qᵢ) ≥ 0` for any positive distributions `p, q`.
2. **Subadditivity & Conditioning Reduces Entropy** (`joint_entropy_le_sum_marginals`,
   `conditioning_reduces_entropy`):
   Proves `H(X, Y) ≤ H(X) + H(Y)` — equivalently `H(X | Y) = H(X, Y) - H(Y) ≤ H(X)` —
   directly from KL non-negativity against the product distribution `p_X(x) · p_Y(y)`.
3. **Shared-Prior ("Legal Sloot") Multi-File Compression Advantage**
   (`shared_prior_beats_independent`):
   Shows that when `M` correlated files share mutual information `I = H_X - H_cond > 0`
   with a shared prior/codebook of size `S`, once `S < M · I`, storing the shared prior
   once and transmitting conditional residuals (`S + M · H_cond`) strictly beats
   independent coding (`M · H_X`).
-/

namespace ShannonRans
namespace ConditionalEntropy

open scoped BigOperators
open Finset

/-- Shannon entropy `H(p) = - ∑ i, p i * log₂(p i)` in bits. -/
noncomputable def shannonEntropy {ι : Type*} [Fintype ι] (p : ι → ℝ) : ℝ :=
  -(∑ i, p i * Real.logb 2 (p i))

/-- **Gibbs' Inequality (KL-Divergence Non-Negativity)**:
For any positive probability distributions `p, q : ι → ℝ` (`∑ p = 1`, `∑ q = 1`),
`D_KL(p ‖ q) = ∑ i, p i * log₂(p i / q i) ≥ 0`. -/
theorem klDivergence_nonneg {ι : Type*} [Fintype ι] (p q : ι → ℝ)
    (hp_pos : ∀ i, 0 < p i) (hq_pos : ∀ i, 0 < q i)
    (hp_sum : ∑ i, p i = 1) (hq_sum : ∑ i, q i = 1) :
    0 ≤ ∑ i, p i * Real.logb 2 (p i / q i) := by
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hterm : ∀ i : ι, p i * Real.log (q i / p i) ≤ q i - p i := by
    intro i
    have hrat_pos : 0 < q i / p i := div_pos (hq_pos i) (hp_pos i)
    have hgibbs : Real.log (q i / p i) ≤ q i / p i - 1 := Real.log_le_sub_one_of_pos hrat_pos
    have hmul := mul_le_mul_of_nonneg_left hgibbs (le_of_lt (hp_pos i))
    have hrhs : p i * (q i / p i - 1) = q i - p i := by
      field_simp [ne_of_gt (hp_pos i)]
    linarith
  have hsum : ∑ i, p i * Real.log (q i / p i) ≤ ∑ i, (q i - p i) :=
    Finset.sum_le_sum fun i _ => hterm i
  have hrhs_zero : ∑ i, (q i - p i) = 0 := by
    rw [Finset.sum_sub_distrib, hq_sum, hp_sum, sub_self]
  have hneg : 0 ≤ ∑ i, p i * Real.log (p i / q i) := by
    have hflip : ∀ i : ι, p i * Real.log (p i / q i) = -(p i * Real.log (q i / p i)) := by
      intro i
      rw [Real.log_div (ne_of_gt (hp_pos i)) (ne_of_gt (hq_pos i)),
          Real.log_div (ne_of_gt (hq_pos i)) (ne_of_gt (hp_pos i))]
      ring
    simp_rw [hflip, Finset.sum_neg_distrib]
    linarith
  have hlogb : ∑ i, p i * Real.logb 2 (p i / q i) =
      (∑ i, p i * Real.log (p i / q i)) / Real.log 2 := by
    simp only [Real.logb]
    have hmul : ∀ i : ι, p i * (Real.log (p i / q i) / Real.log 2) =
        (p i * Real.log (p i / q i)) / Real.log 2 := fun i => by ring
    simp_rw [hmul, ← Finset.sum_div]
  rw [hlogb]
  exact div_nonneg hneg (le_of_lt hlog2_pos)

/-- **Subadditivity of Joint Entropy (`H(X, Y) ≤ H(X) + H(Y)`)**:
For any positive joint distribution `pXY` on `α × β` with marginals `pX` and `pY`,
the joint entropy is at most the sum of the marginal entropies. -/
theorem joint_entropy_le_sum_marginals {α β : Type*} [Fintype α] [Fintype β]
    [Nonempty α] [Nonempty β]
    (pXY : α × β → ℝ) (hp_pos : ∀ xy, 0 < pXY xy) (hp_sum : ∑ xy, pXY xy = 1) :
    let pX : α → ℝ := fun x => ∑ y : β, pXY (x, y)
    let pY : β → ℝ := fun y => ∑ x : α, pXY (x, y)
    shannonEntropy pXY ≤ shannonEntropy pX + shannonEntropy pY := by
  intro pX pY
  have hpX_pos : ∀ x : α, 0 < pX x := fun x =>
    Finset.sum_pos (fun y _ => hp_pos (x, y)) Finset.univ_nonempty
  have hpY_pos : ∀ y : β, 0 < pY y := fun y =>
    Finset.sum_pos (fun x _ => hp_pos (x, y)) Finset.univ_nonempty
  have hpX_sum : ∑ x : α, pX x = 1 := by
    dsimp only [pX]
    rw [← Fintype.sum_prod_type']
    exact hp_sum
  have hpY_sum : ∑ y : β, pY y = 1 := by
    dsimp only [pY]
    rw [Finset.sum_comm, ← Fintype.sum_prod_type']
    exact hp_sum
  let q : α × β → ℝ := fun xy => pX xy.1 * pY xy.2
  have hq_pos : ∀ xy, 0 < q xy := fun xy => mul_pos (hpX_pos xy.1) (hpY_pos xy.2)
  have hq_sum : ∑ xy : α × β, q xy = 1 := by
    dsimp only [q]
    rw [Fintype.sum_prod_type]
    have hfac : ∑ x : α, ∑ y : β, pX x * pY y = (∑ x : α, pX x) * (∑ y : β, pY y) := by
      simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
    rw [hfac, hpX_sum, hpY_sum, mul_one]
  have hkl := klDivergence_nonneg pXY q hp_pos hq_pos hp_sum hq_sum
  have hexpand : ∑ xy : α × β, pXY xy * Real.logb 2 (pXY xy / q xy) =
      -shannonEntropy pXY + shannonEntropy pX + shannonEntropy pY := by
    have hterm : ∀ xy : α × β, pXY xy * Real.logb 2 (pXY xy / q xy) =
        pXY xy * Real.logb 2 (pXY xy) -
        pXY xy * Real.logb 2 (pX xy.1) -
        pXY xy * Real.logb 2 (pY xy.2) := by
      intro xy
      dsimp only [q]
      rw [Real.logb_div (ne_of_gt (hp_pos xy)) (ne_of_gt (mul_pos (hpX_pos xy.1) (hpY_pos xy.2))),
          Real.logb_mul (ne_of_gt (hpX_pos xy.1)) (ne_of_gt (hpY_pos xy.2))]
      ring
    simp_rw [hterm, Finset.sum_sub_distrib]
    have hX : ∑ xy : α × β, pXY xy * Real.logb 2 (pX xy.1) =
        ∑ x : α, pX x * Real.logb 2 (pX x) := by
      rw [Fintype.sum_prod_type]
      refine Finset.sum_congr rfl fun x _ => ?_
      dsimp only
      rw [← Finset.sum_mul]
    have hY : ∑ xy : α × β, pXY xy * Real.logb 2 (pY xy.2) =
        ∑ y : β, pY y * Real.logb 2 (pY y) := by
      rw [Fintype.sum_prod_type, Finset.sum_comm]
      refine Finset.sum_congr rfl fun y _ => ?_
      dsimp only
      rw [← Finset.sum_mul]
    rw [hX, hY]
    unfold shannonEntropy
    ring
  linarith

/-- **Conditioning Reduces Entropy (`H(X | Y) ≤ H(X)`)**:
The conditional entropy `H(X | Y) = H(X, Y) - H(Y)` is never larger than `H(X)`,
justifying adaptive context modeling (`Order-k` / predictive priors) inside `rANS`. -/
theorem conditioning_reduces_entropy {α β : Type*} [Fintype α] [Fintype β]
    [Nonempty α] [Nonempty β]
    (pXY : α × β → ℝ) (hp_pos : ∀ xy, 0 < pXY xy) (hp_sum : ∑ xy, pXY xy = 1) :
    let pX : α → ℝ := fun x => ∑ y : β, pXY (x, y)
    let pY : β → ℝ := fun y => ∑ x : α, pXY (x, y)
    shannonEntropy pXY - shannonEntropy pY ≤ shannonEntropy pX := by
  have h := joint_entropy_le_sum_marginals pXY hp_pos hp_sum
  dsimp only at h ⊢
  linarith

/-- **Shared-Prior ("Legal Sloot") Multi-File Compression Advantage**:
When `M` correlated files each have marginal entropy `H_X` and conditional entropy `H_cond`
given a shared prior of size `S`, transmitting the shared prior once plus `M` conditional
residuals strictly beats independent coding whenever `S < M * (H_X - H_cond)`. -/
theorem shared_prior_beats_independent (S H_X H_cond : ℝ) (M : ℕ)
    (hgain : S < (M : ℝ) * (H_X - H_cond)) :
    S + (M : ℝ) * H_cond < (M : ℝ) * H_X := by
  linarith

end ConditionalEntropy
end ShannonRans
