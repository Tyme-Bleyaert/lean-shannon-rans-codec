# lean-shannon-rans-codec

Lean 4 / Mathlib formalization of the core theorems behind Shannon-optimal Range Asymmetric Numeral Systems (`rANS`), conditional-entropy context modeling, and orthogonal 2D Haar rate–distortion transform coding, accompanied by verified native Rust and Python codec implementations.

This repository is the constructive companion to `lean-sloot-coding-bounds`. While universal lossless compression into 8 KB is impossible by Shannon's source coding theorem, combining orthogonal transform sparsification, temporal/context prediction, deadzone quantization, and fractional-bit `rANS` entropy coding approaches the true Shannon and rate–distortion limits directly.

## Formalized Results

All 32 public declarations are organized across three modules under `ShannonRans`:

### `ShannonRans.Rans` (18 declarations)
- **Exact single-step bijection** (`ransEncodeStep`, `ransDecodeStep`, `ransEncodeStep_div`, `ransEncodeStep_mod`, `rans_step_roundtrip`): proves `ransDecodeStep M f c (ransEncodeStep M f c x) = x` for all `x : ℕ`, `f > 0`, and `c + f ≤ M`.
- **Full-alphabet table & list round-trip** (`RansTable`, `ransEncodeSym`, `ransDecodeSym`, `rans_sym_roundtrip`, `ransEncodeList`, `ransDecodeList`, `rans_list_roundtrip`): proves bit-for-bit lossless encoding and LIFO decoding for arbitrary finite symbol sequences `msg : List (Fin A)` over any valid frequency table.
- **Renormalization bit conservation** (`ransRenormEmit`, `ransRenormRefill`, `rans_renorm_roundtrip`): proves emitting and refilling `b`-bit words is an exact bijection.
- **Fractional-bit Shannon optimality** (`rans_step_linear_bound`, `rans_step_multiplicative_bound`, `rans_step_log2_overhead_bound`): proves that for any state `x ≥ L > 0`, encoding a symbol with probability `p = f / M` increases `log₂(state)` by at most
  $$\log_2(x') - \log_2(x) \le -\log_2(f / M) + \log_2(1 + M / L),$$
  converging to the exact Shannon self-information $-\log_2(p)$ as $L / M \to \infty$.

### `ShannonRans.ConditionalEntropy` (5 declarations)
- **Gibbs' inequality** (`shannonEntropy`, `klDivergence_nonneg`): proves $D_{\mathrm{KL}}(p \| q) \ge 0$ in base-2 bits for any positive probability distributions $p, q$.
- **Subadditivity & conditioning** (`joint_entropy_le_sum_marginals`, `conditioning_reduces_entropy`): proves $H(X, Y) \le H(X) + H(Y)$ and $H(X \mid Y) = H(X, Y) - H(Y) \le H(X)$, justifying Order-$k$ context modeling inside `rANS`.
- **Shared-prior multi-file advantage** (`shared_prior_beats_independent`): proves that storing a shared prior of size $S$ plus $M$ conditional residuals ($S + M \cdot H_{\mathrm{cond}}$) strictly beats independent coding ($M \cdot H_X$) whenever $S < M (H_X - H_{\mathrm{cond}})$.

### `ShannonRans.TransformRD` (9 declarations)
- **Orthogonal 2×2 Haar wavelet** (`haar2D`, `haar2DInv`, `haar2D_inv_roundtrip`, `haar2D_parseval_energy`, `haar2D_mse_isometry`): proves exact invertibility, Parseval energy conservation ($LL^2 + LH^2 + HL^2 + HH^2 = a^2 + b^2 + c^2 + d^2$), and exact pixel-to-transform MSE isometry.
- **Uniform scalar quantization bounds** (`uniformQuantize`, `uniformQuantize_abs_error_le`, `uniformQuantize_sq_error_le`): proves $|x - q\Delta| \le \Delta / 2$ and $(x - q\Delta)^2 \le \Delta^2 / 4$ for $\Delta > 0$.
- **Sparse deadzone MSE guarantee** (`deadzone_block_mse_bound`): proves that zeroing coefficients in $Z$ and uniformly quantizing surviving coefficients in $S$ with step $\Delta$ bounds total squared reconstruction error by $\sum_{i \in Z} c_i^2 + |S| \cdot \Delta^2 / 4$.

## Scope & Limitations

- `ShannonRans.Rans` formalizes the exact unbounded-natural `rANS` step bijection, multi-symbol list round-trip, `b`-bit word renormalization bijection, and single-step `log₂` overhead bound. It does not formalize finite-width `u32`/`u64` integer overflow invariants of the streaming Rust encoder loop in `bench/shannon_rans_codec.rs`.
- `ShannonRans.ConditionalEntropy` assumes strictly positive probabilities (`0 < p i`) on finite types; boundary zero-probability terms (`0 · log 0 = 0`) are not modeled.
- In the lossy video benchmark, compression ratios of `126×–194×` (`5.27–8.09 KB` for a 1,024 KB 64-frame clip) apply to smooth, structured moving-object video at `35–38 dB` PSNR. High-motion noisy video has higher conditional entropy and requires correspondingly higher bitrates for the same PSNR, consistent with rate–distortion theory.

## Building & Verification

Requires Lean 4 (`v4.37.0-rc2`, pinned in `lean-toolchain`) and `lake`:

```bash
lake build ShannonRans
```

The build passes with zero errors, zero warnings (`relaxedAutoImplicit=false`, `weak.linter.mathlibStandardSet=true`), zero `sorry`s, and standard axioms only (`propext`, `Classical.choice`, `Quot.sound`).

## Benchmarks

The `bench/` directory provides standalone, zero-dependency reference codecs implementing the formalized pipeline:

- `bench/shannon_rans_codec.rs`: native Rust 32-bit `rANS` (Order-0, Order-1 Markov, shared-prior delta coding, and a multi-level 2D Haar + temporal delta + deadzone + `rANS` video codec). Compile with `rustc -O bench/shannon_rans_codec.rs -o shannon_rans_codec`.
- `bench/bench_shannon_rans.py`: pure-stdlib Python `rANS` encoder/decoder compared directly against `zlib -9`, `bz2 -9`, and `lzma -6`.

### 1. Lossless Entropy-Coding Accuracy (Bit-Exact Round-Trip Verified)

| Workload | Exact Entropy | Verified `rANS` | Overhead | Baselines | Throughput (Rust) |
| --- | --- | --- | --- | --- | --- |
| Skewed binary (`p=0.90`, 200K syms, Rust) | `0.4710 b/s` | `0.4711 b/s` | `+0.0001 b/s` | Huffman `≥ 1.0000 b/s` | `135.2 MB/s` enc, `221.5 MB/s` dec |
| Skewed binary (`p=0.90`, 100K syms, Python) | `0.4644 b/s` | `0.4646 b/s` (`5,808 B`) | `+0.0002 b/s` | `zlib -9`: `7,971 B`, `bz2 -9`: `7,293 B`, `lzma -6`: `7,668 B` | — |
| Order-1 Markov (32-sym, 150K syms, Rust) | `H₀ = 4.9998`, `H₁ = 1.9488 b/s` | `O0 = 5.0002`, `O1 = 1.9491 b/s` | `+0.0004 b/s` | `2.57×` gain from conditioning | — |
| Shared-prior (`16 × 16 KB`, 3% delta, Rust) | — | `26,670 B` total (`642 B`/delta) | — | Independent: `262,462 B` (`9.8×` reduction) | — |

### 2. Lossy 2D Haar + Temporal Delta + Deadzone + `rANS` Video (`64 × 128 × 128 = 1,024 KB` raw)

Lossless baselines on the same 1,048,576-byte video: `zlib -9` = `249,848 B` (`4.2×`), `bz2 -9` = `134,267 B` (`7.8×`), `lzma -6` = `160,356 B` (`6.5×`).

| Quantization Step (`I`, `P`) | Compressed Size | Ratio | PSNR | Non-Zero Coeffs | Rust Timing |
| --- | --- | --- | --- | --- | --- |
| `(6.0, 6.0)` | `30,944 B` (`30.22 KB`) | `33.9×` | `45.81 dB` | `3.14%` | `16.0 ms` enc / `7.6 ms` dec |
| `(12.0, 14.0)` | `14,060 B` (`13.73 KB`) | `74.6×` | `41.22 dB` | `1.18%` | `14.6 ms` enc / `7.6 ms` dec |
| `(20.0, 24.0)` | `8,286 B` (`8.09 KB`) | `126.5×` | `38.14 dB` | `0.61%` | `14.5 ms` enc / `7.2 ms` dec |
| `(32.0, 40.0)` | `5,394 B` (`5.27 KB`) | `194.4×` | `35.34 dB` | `0.34%` | `14.7 ms` enc / `6.9 ms` dec |

## License & Authorship

Author: Tyme Bleyaert. Licensed under the [Apache License 2.0](LICENSE).

Proof drafting and Lean 4 implementation were developed with AI assistance. All 32 public declarations are machine-checked by Lean 4 with zero sorrys and standard axioms only.
