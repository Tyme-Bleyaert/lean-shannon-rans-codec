/-
Copyright (c) 2026 Tyme Bleyaert. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Tyme Bleyaert
-/
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Orthogonal 2D Haar Transform & Rate–Distortion Quantization Bounds

To push visual/media compression into the extreme `50×–250×` regime without violating
Shannon's lossless bound, practical codecs transform pixels into an orthogonal frequency
basis, zero small high-frequency coefficients (deadzone thresholding), quantize surviving
coefficients, and entropy-code the sparse stream with `rANS`.

This module formally verifies the mathematical guarantees of that pipeline:

1. **2×2 Orthogonal Haar Wavelet** (`haar2D`, `haar2DInv`, `haar2D_inv_roundtrip`,
   `haar2D_parseval_energy`, `haar2D_mse_isometry`):
   Proves exact invertibility, Parseval energy conservation
   `LL² + LH² + HL² + HH² = a² + b² + c² + d²`, and exact pixel-vs-frequency MSE isometry.
2. **Uniform Scalar Quantization Error Bound** (`uniformQuantize`,
   `uniformQuantize_abs_error_le`, `uniformQuantize_sq_error_le`):
   Proves that nearest-integer quantization with step `Δ > 0` incurs error `|x - q Δ| ≤ Δ / 2`
   and squared error `(x - q Δ)² ≤ Δ² / 4`.
3. **Sparse Deadzone Transform MSE Guarantee** (`deadzone_block_mse_bound`):
   Proves that zeroing coefficients with `|cᵢ| ≤ τ` (`i ∈ Z`) and quantizing surviving
   coefficients (`i ∈ S`) with step `Δ` bounds total squared reconstruction error by
   `∑_{i ∈ Z} cᵢ² + #S · (Δ² / 4)`.
-/

namespace ShannonRans
namespace TransformRD

open scoped BigOperators
open Finset

/-- Normalized orthogonal `2 × 2` Haar wavelet transform `(a, b, c, d) ↦ (LL, LH, HL, HH)`. -/
noncomputable def haar2D (a b c d : ℝ) : ℝ × ℝ × ℝ × ℝ :=
  ((a + b + c + d) / 2, (a + b - c - d) / 2, (a - b + c - d) / 2, (a - b - c + d) / 2)

/-- Exact inverse `2 × 2` orthogonal Haar wavelet transform `(LL, LH, HL, HH) ↦ (a, b, c, d)`. -/
noncomputable def haar2DInv (LL LH HL HH : ℝ) : ℝ × ℝ × ℝ × ℝ :=
  ((LL + LH + HL + HH) / 2, (LL + LH - HL - HH) / 2,
   (LL - LH + HL - HH) / 2, (LL - LH - HL + HH) / 2)

/-- **Exact Lossless Invertibility of the `2 × 2` Haar Transform**. -/
theorem haar2D_inv_roundtrip (a b c d : ℝ) :
    let t := haar2D a b c d
    haar2DInv t.1 t.2.1 t.2.2.1 t.2.2.2 = (a, b, c, d) := by
  simp only [haar2D, haar2DInv, Prod.mk.injEq]
  refine ⟨by ring, by ring, by ring, by ring⟩

/-- **Parseval Energy Conservation for `2 × 2` Orthogonal Haar**:
`LL² + LH² + HL² + HH² = a² + b² + c² + d²`. -/
theorem haar2D_parseval_energy (a b c d : ℝ) :
    let t := haar2D a b c d
    t.1 ^ 2 + t.2.1 ^ 2 + t.2.2.1 ^ 2 + t.2.2.2 ^ 2 =
      a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2 := by
  simp only [haar2D]
  ring

/-- **Exact Pixel-to-Transform MSE Isometry**:
Reconstructing a `2 × 2` block from quantized Haar coefficients `(LL', LH', HL', HH')`
incurs the exact same total squared error in the pixel domain as in the transform domain. -/
theorem haar2D_mse_isometry (a b c d LL' LH' HL' HH' : ℝ) :
    let t := haar2D a b c d
    let r := haar2DInv LL' LH' HL' HH'
    (a - r.1) ^ 2 + (b - r.2.1) ^ 2 + (c - r.2.2.1) ^ 2 + (d - r.2.2.2) ^ 2 =
      (t.1 - LL') ^ 2 + (t.2.1 - LH') ^ 2 + (t.2.2.1 - HL') ^ 2 + (t.2.2.2 - HH') ^ 2 := by
  simp only [haar2D, haar2DInv]
  ring

/-- Uniform scalar quantization index `q = ⌊x / Δ + 1 / 2⌋` (nearest integer). -/
noncomputable def uniformQuantize (Δ x : ℝ) : ℤ :=
  ⌊x / Δ + (1 : ℝ) / 2⌋

/-- **Uniform Quantization Absolute Error Bound**:
For any step `Δ > 0`, `|x - (uniformQuantize Δ x : ℝ) * Δ| ≤ Δ / 2`. -/
theorem uniformQuantize_abs_error_le (Δ x : ℝ) (hΔ : 0 < Δ) :
    |x - (uniformQuantize Δ x : ℝ) * Δ| ≤ Δ / 2 := by
  set q : ℤ := uniformQuantize Δ x
  have hlo : (q : ℝ) ≤ x / Δ + (1 : ℝ) / 2 := Int.floor_le _
  have hhi : x / Δ + (1 : ℝ) / 2 < (q : ℝ) + 1 := Int.lt_floor_add_one _
  have h1 : -((1 : ℝ) / 2) ≤ x / Δ - (q : ℝ) := by linarith
  have h2 : x / Δ - (q : ℝ) ≤ (1 : ℝ) / 2 := by linarith
  have hmul1 : -((1 : ℝ) / 2) * Δ ≤ (x / Δ - (q : ℝ)) * Δ :=
    mul_le_mul_of_nonneg_right h1 (le_of_lt hΔ)
  have hmul2 : (x / Δ - (q : ℝ)) * Δ ≤ ((1 : ℝ) / 2) * Δ :=
    mul_le_mul_of_nonneg_right h2 (le_of_lt hΔ)
  have heq : (x / Δ - (q : ℝ)) * Δ = x - (q : ℝ) * Δ := by
    have hΔ0 : Δ ≠ 0 := ne_of_gt hΔ
    field_simp [hΔ0]
  rw [heq] at hmul1 hmul2
  rw [abs_le]
  constructor <;> linarith

/-- **Uniform Quantization Squared Error Bound**:
For any step `Δ > 0`, `(x - (uniformQuantize Δ x : ℝ) * Δ)² ≤ Δ² / 4`. -/
theorem uniformQuantize_sq_error_le (Δ x : ℝ) (hΔ : 0 < Δ) :
    (x - (uniformQuantize Δ x : ℝ) * Δ) ^ 2 ≤ Δ ^ 2 / 4 := by
  have habs := uniformQuantize_abs_error_le Δ x hΔ
  have hbounds := abs_le.mp habs
  nlinarith

/-- **Sparse Deadzone Transform MSE Bound**:
Partitioning transform coefficients `I` into zeroed coefficients `Z` (`q̂ i = 0`) and
uniformly quantized surviving coefficients `S` (`q̂ i = uniformQuantize Δ (c i) * Δ`),
total squared error is bounded by `∑_{i ∈ Z} (c i)² + #S * (Δ² / 4)`. -/
theorem deadzone_block_mse_bound {ι : Type*} [DecidableEq ι]
    (Z S : Finset ι) (hdisj : Disjoint Z S)
    (c cHat : ι → ℝ) (Δ : ℝ) (hΔ : 0 < Δ)
    (hZ : ∀ i ∈ Z, cHat i = 0)
    (hS : ∀ i ∈ S, cHat i = (uniformQuantize Δ (c i) : ℝ) * Δ) :
    ∑ i ∈ Z ∪ S, (c i - cHat i) ^ 2 ≤
      (∑ i ∈ Z, (c i) ^ 2) + (S.card : ℝ) * (Δ ^ 2 / 4) := by
  rw [Finset.sum_union hdisj]
  have hZ_sum : ∑ i ∈ Z, (c i - cHat i) ^ 2 = ∑ i ∈ Z, (c i) ^ 2 := by
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [hZ i hi, sub_zero]
  have hS_sum : ∑ i ∈ S, (c i - cHat i) ^ 2 ≤ (S.card : ℝ) * (Δ ^ 2 / 4) := by
    calc ∑ i ∈ S, (c i - cHat i) ^ 2
        ≤ ∑ _i ∈ S, (Δ ^ 2 / 4) := by
          refine Finset.sum_le_sum fun i hi => ?_
          rw [hS i hi]
          exact uniformQuantize_sq_error_le Δ (c i) hΔ
      _ = (S.card : ℝ) * (Δ ^ 2 / 4) := by simp
  linarith

end TransformRD
end ShannonRans
