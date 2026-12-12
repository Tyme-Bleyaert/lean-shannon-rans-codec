// Verified Shannon-Optimal Codec: rANS + Order-1 Context Modeling + 2D Haar Video R-D Engine
// (lean-shannon-rans-codec) — Zero external crates.
//
// Compile & run:
//   rustc -O bench/shannon_rans_codec.rs -o shannon_rans_codec
//   ./shannon_rans_codec

use std::time::Instant;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS; // M = 4096
const RANS_L: u32 = 1 << 16; // Renormalization lower bound L = 65536 (16-bit word output)

#[derive(Clone)]
struct RansModel {
    freq: Vec<u16>,
    cum: Vec<u16>,
    sym_of: Vec<u16>, // slot r in [0, M) -> symbol
}

impl RansModel {
    fn from_counts(counts: &[u64]) -> Self {
        let a = counts.len();
        let total: u64 = counts.iter().sum();
        let mut freq = vec![0u32; a];
        let mut active = Vec::new();
        for (i, &c) in counts.iter().enumerate() {
            if c > 0 {
                active.push(i);
            }
        }
        assert!(!active.is_empty());
        assert!(active.len() <= PROB_SCALE as usize);

        // Assign scaled frequencies >= 1 for every active symbol, summing exactly to M = 4096
        let mut sum = 0u32;
        for &i in &active {
            let f = ((counts[i] as u128 * PROB_SCALE as u128) / total as u128) as u32;
            let f = f.max(1);
            freq[i] = f;
            sum += f;
        }
        // Adjust largest active symbols to hit exact PROB_SCALE
        while sum > PROB_SCALE {
            let mut best = active[0];
            for &i in &active {
                if freq[i] > freq[best] {
                    best = i;
                }
            }
            freq[best] -= 1;
            sum -= 1;
        }
        while sum < PROB_SCALE {
            let mut best = active[0];
            for &i in &active {
                if counts[i] > counts[best] {
                    best = i;
                }
            }
            freq[best] += 1;
            sum += 1;
        }

        let mut cum = vec![0u16; a];
        let mut sym_of = vec![0u16; PROB_SCALE as usize];
        let mut acc = 0u32;
        for i in 0..a {
            cum[i] = acc as u16;
            for r in acc..(acc + freq[i]) {
                sym_of[r as usize] = i as u16;
            }
            acc += freq[i];
        }
        assert_eq!(acc, PROB_SCALE);

        Self {
            freq: freq.into_iter().map(|x| x as u16).collect(),
            cum,
            sym_of,
        }
    }
}

struct RansEncoder {
    state: u32,
    words: Vec<u16>,
}

impl RansEncoder {
    fn new() -> Self {
        Self {
            state: RANS_L,
            words: Vec::new(),
        }
    }

    #[inline]
    fn encode_sym(&mut self, model: &RansModel, sym: usize) {
        let f = model.freq[sym] as u32;
        let c = model.cum[sym] as u32;
        // Renormalize before step so state stays in [L, L * 2^16) after step
        let x_max = ((RANS_L >> PROB_BITS) << 16) * f;
        while self.state >= x_max {
            self.words.push((self.state & 0xFFFF) as u16);
            self.state >>= 16;
        }
        // Exact verified formula: x' = (x / f) * M + c + (x % f)
        self.state = ((self.state / f) << PROB_BITS) + c + (self.state % f);
    }

    fn finish(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + self.words.len() * 2);
        out.extend_from_slice(&self.state.to_le_bytes());
        for &w in self.words.iter().rev() {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

struct RansDecoder<'a> {
    state: u32,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> RansDecoder<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        let state = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        Self {
            state,
            bytes,
            pos: 4,
        }
    }

    #[inline]
    fn decode_sym(&mut self, model: &RansModel) -> usize {
        let slot = (self.state & (PROB_SCALE - 1)) as usize;
        let sym = model.sym_of[slot] as usize;
        let f = model.freq[sym] as u32;
        let c = model.cum[sym] as u32;
        // Exact verified inverse: x = f * (x' / M) + (x' % M - c)
        self.state = f * (self.state >> PROB_BITS) + (slot as u32 - c);
        while self.state < RANS_L && self.pos + 2 <= self.bytes.len() {
            let w = u16::from_le_bytes([self.bytes[self.pos], self.bytes[self.pos + 1]]) as u32;
            self.pos += 2;
            self.state = (self.state << 16) | w;
        }
        sym
    }
}

fn shannon_entropy_order0(data: &[u8]) -> f64 {
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let n = data.len() as f64;
    let mut h = 0.0;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / n;
            h -= p * p.log2();
        }
    }
    h
}

fn shannon_entropy_order1(data: &[u8]) -> f64 {
    let mut pair_counts = vec![0u64; 256 * 256];
    let mut ctx_counts = [0u64; 256];
    let mut prev = 0usize;
    for &b in data {
        pair_counts[prev * 256 + b as usize] += 1;
        ctx_counts[prev] += 1;
        prev = b as usize;
    }
    let n = data.len() as f64;
    let mut h = 0.0;
    for ctx in 0..256 {
        if ctx_counts[ctx] == 0 {
            continue;
        }
        let pc = ctx_counts[ctx] as f64 / n;
        let mut h_c = 0.0;
        for sym in 0..256 {
            let c = pair_counts[ctx * 256 + sym];
            if c > 0 {
                let p = c as f64 / ctx_counts[ctx] as f64;
                h_c -= p * p.log2();
            }
        }
        h += pc * h_c;
    }
    h
}

fn encode_order0(data: &[u8]) -> (RansModel, Vec<u8>) {
    let mut counts = vec![0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let model = RansModel::from_counts(&counts);
    let mut enc = RansEncoder::new();
    for &b in data.iter().rev() {
        enc.encode_sym(&model, b as usize);
    }
    (model, enc.finish())
}

fn decode_order0(model: &RansModel, bytes: &[u8], len: usize) -> Vec<u8> {
    let mut dec = RansDecoder::new(bytes);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(dec.decode_sym(model) as u8);
    }
    out
}

fn encode_order1(data: &[u8], alphabet: usize) -> (Vec<Option<RansModel>>, Vec<u8>) {
    let mut counts = vec![vec![0u64; alphabet]; alphabet];
    let mut prev = 0usize;
    for &b in data {
        counts[prev][b as usize] += 1;
        prev = b as usize;
    }
    let models: Vec<Option<RansModel>> = counts
        .iter()
        .map(|row| {
            if row.iter().any(|&c| c > 0) {
                Some(RansModel::from_counts(row))
            } else {
                None
            }
        })
        .collect();
    let mut enc = RansEncoder::new();
    for i in (0..data.len()).rev() {
        let ctx = if i == 0 { 0usize } else { data[i - 1] as usize };
        let sym = data[i] as usize;
        enc.encode_sym(models[ctx].as_ref().unwrap(), sym);
    }
    (models, enc.finish())
}

fn decode_order1(models: &[Option<RansModel>], bytes: &[u8], len: usize) -> Vec<u8> {
    let mut dec = RansDecoder::new(bytes);
    let mut out = Vec::with_capacity(len);
    let mut prev = 0usize;
    for _ in 0..len {
        let sym = dec.decode_sym(models[prev].as_ref().unwrap());
        out.push(sym as u8);
        prev = sym;
    }
    out
}

// ==================== Multi-Level 2D Orthogonal Haar Wavelet Video Codec ====================

fn haar2d_forward(img: &mut [f64], w: usize, levels: usize) {
    let mut size = w;
    let mut tmp = vec![0.0f64; w * w];
    for _ in 0..levels {
        let half = size / 2;
        for r in 0..half {
            for c in 0..half {
                let a = img[(2 * r) * w + (2 * c)];
                let b = img[(2 * r) * w + (2 * c + 1)];
                let cc = img[(2 * r + 1) * w + (2 * c)];
                let d = img[(2 * r + 1) * w + (2 * c + 1)];
                // Exact orthogonal 2D Haar matching ShannonRans/TransformRD.lean
                tmp[r * w + c] = (a + b + cc + d) * 0.5;
                tmp[r * w + (c + half)] = (a - b + cc - d) * 0.5;
                tmp[(r + half) * w + c] = (a + b - cc - d) * 0.5;
                tmp[(r + half) * w + (c + half)] = (a - b - cc + d) * 0.5;
            }
        }
        for r in 0..size {
            for c in 0..size {
                img[r * w + c] = tmp[r * w + c];
            }
        }
        size = half;
    }
}

fn haar2d_inverse(img: &mut [f64], w: usize, levels: usize) {
    let mut size = w >> levels;
    let mut tmp = vec![0.0f64; w * w];
    for _ in 0..levels {
        let half = size;
        size *= 2;
        for r in 0..half {
            for c in 0..half {
                let ll = img[r * w + c];
                let hl = img[r * w + (c + half)];
                let lh = img[(r + half) * w + c];
                let hh = img[(r + half) * w + (c + half)];
                tmp[(2 * r) * w + (2 * c)] = (ll + lh + hl + hh) * 0.5;
                tmp[(2 * r) * w + (2 * c + 1)] = (ll + lh - hl - hh) * 0.5;
                tmp[(2 * r + 1) * w + (2 * c)] = (ll - lh + hl - hh) * 0.5;
                tmp[(2 * r + 1) * w + (2 * c + 1)] = (ll - lh - hl + hh) * 0.5;
            }
        }
        for r in 0..size {
            for c in 0..size {
                img[r * w + c] = tmp[r * w + c];
            }
        }
    }
}

fn generate_synthetic_video(frames: usize, w: usize) -> Vec<Vec<u8>> {
    let mut vid = Vec::with_capacity(frames);
    for t in 0..frames {
        let tf = t as f64;
        let mut f = vec![0u8; w * w];
        let cx1 = 40.0 + 48.0 * (tf * 0.08).sin();
        let cy1 = 64.0 + 30.0 * (tf * 0.11).cos();
        let cx2 = 85.0 - 35.0 * (tf * 0.06).cos();
        let cy2 = 50.0 + 35.0 * (tf * 0.09).sin();
        for y in 0..w {
            for x in 0..w {
                let xf = x as f64;
                let yf = y as f64;
                let bg = 35.0 + 0.55 * xf + 0.45 * yf + 12.0 * ((xf + tf * 0.5) * 0.04).sin();
                let d1 = ((xf - cx1).powi(2) + (yf - cy1).powi(2)).sqrt();
                let s1 = 115.0 * (-d1 * d1 / 420.0).exp();
                let d2 = ((xf - cx2).powi(2) + (yf - cy2).powi(2)).sqrt();
                let s2 = 95.0 * (-d2 * d2 / 320.0).exp();
                let val = (bg + s1 + s2).clamp(0.0, 255.0).round() as u8;
                f[y * w + x] = val;
            }
        }
        vid.push(f);
    }
    vid
}

// Sparse token alphabet for quantized Haar coefficients:
//   0..=63  : zero-run of length 1..=64
//   64      : zero-run of length 256
//   65..=191: signed small values -63..=+63 (excluding 0 -> offset by 128)
//   192     : escape for larger signed value (followed by 2 bytes via extra stream)
fn pack_sparse_tokens(coeffs: &[i32]) -> (Vec<u8>, Vec<i16>) {
    let mut tokens = Vec::new();
    let mut escapes = Vec::new();
    let mut i = 0;
    while i < coeffs.len() {
        if coeffs[i] == 0 {
            let mut run = 0usize;
            while i + run < coeffs.len() && coeffs[i + run] == 0 {
                run += 1;
            }
            i += run;
            while run >= 256 {
                tokens.push(64);
                run -= 256;
            }
            while run > 0 {
                let step = run.min(64);
                tokens.push((step - 1) as u8);
                run -= step;
            }
        } else {
            let v = coeffs[i];
            if (-63..=63).contains(&v) {
                tokens.push((128 + v) as u8);
            } else {
                tokens.push(192);
                escapes.push(v as i16);
            }
            i += 1;
        }
    }
    (tokens, escapes)
}

fn unpack_sparse_tokens(tokens: &[u8], escapes: &[i16], total_len: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(total_len);
    let mut esc_idx = 0usize;
    for &t in tokens {
        if t <= 63 {
            out.resize(out.len() + (t as usize) + 1, 0);
        } else if t == 64 {
            out.resize(out.len() + 256, 0);
        } else if t == 192 {
            out.push(escapes[esc_idx] as i32);
            esc_idx += 1;
        } else {
            out.push((t as i32) - 128);
        }
    }
    assert_eq!(out.len(), total_len);
    out
}

fn bench_video_codec(vid: &[Vec<u8>], w: usize, delta_i: f64, delta_p: f64, deadzone_mult: f64) {
    let frames = vid.len();
    let n_pix = w * w;
    let levels = 5usize; // 128 -> 4x4 LL base
    let t0 = Instant::now();

    let mut all_q = Vec::with_capacity(frames * n_pix);
    let mut prev_recon = vec![0.0f64; n_pix];
    let mut enc_recons: Vec<Vec<u8>> = Vec::with_capacity(frames);

    for (fi, frame) in vid.iter().enumerate() {
        let mut residual = vec![0.0f64; n_pix];
        if fi == 0 {
            for i in 0..n_pix {
                residual[i] = frame[i] as f64;
            }
        } else {
            for i in 0..n_pix {
                residual[i] = frame[i] as f64 - prev_recon[i];
            }
        }
        haar2d_forward(&mut residual, w, levels);
        let step = if fi == 0 { delta_i } else { delta_p };
        let thresh = step * deadzone_mult;
        let mut q_frame = vec![0i32; n_pix];
        for i in 0..n_pix {
            let v = residual[i];
            let q = if v.abs() < thresh {
                0
            } else {
                (v / step).round() as i32
            };
            q_frame[i] = q;
            residual[i] = (q as f64) * step;
        }
        all_q.extend_from_slice(&q_frame);
        haar2d_inverse(&mut residual, w, levels);
        let mut rec_u8 = vec![0u8; n_pix];
        for i in 0..n_pix {
            let val = if fi == 0 {
                residual[i]
            } else {
                prev_recon[i] + residual[i]
            }
            .clamp(0.0, 255.0);
            prev_recon[i] = val;
            rec_u8[i] = val.round() as u8;
        }
        enc_recons.push(rec_u8);
    }

    let (tokens, escapes) = pack_sparse_tokens(&all_q);
    let (model, payload) = encode_order0(&tokens);
    let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Header overhead: active symbol table (~2 bytes/active sym) + escapes
    let active_syms = model.freq.iter().filter(|&&f| f > 0).count();
    let total_bytes = payload.len() + escapes.len() * 2 + active_syms * 2 + 16;

    // Full decoder verification
    let t1 = Instant::now();
    let dec_tokens = decode_order0(&model, &payload, tokens.len());
    assert_eq!(dec_tokens, tokens);
    let dec_q = unpack_sparse_tokens(&dec_tokens, &escapes, all_q.len());
    assert_eq!(dec_q, all_q);

    let mut dec_prev = vec![0.0f64; n_pix];
    let mut mse_sum = 0.0f64;
    for fi in 0..frames {
        let step = if fi == 0 { delta_i } else { delta_p };
        let mut residual = vec![0.0f64; n_pix];
        for i in 0..n_pix {
            residual[i] = (dec_q[fi * n_pix + i] as f64) * step;
        }
        haar2d_inverse(&mut residual, w, levels);
        for i in 0..n_pix {
            let val = if fi == 0 {
                residual[i]
            } else {
                dec_prev[i] + residual[i]
            }
            .clamp(0.0, 255.0);
            dec_prev[i] = val;
            let rec = val.round() as u8;
            assert_eq!(rec, enc_recons[fi][i]);
            let diff = (vid[fi][i] as f64) - (rec as f64);
            mse_sum += diff * diff;
        }
    }
    let dec_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let raw_bytes = frames * n_pix;
    let mse = mse_sum / (raw_bytes as f64);
    let psnr = 10.0 * (255.0f64 * 255.0 / mse).log10();
    let ratio = (raw_bytes as f64) / (total_bytes as f64);
    let nnz = all_q.iter().filter(|&&x| x != 0).count();
    println!(
        "  step=({:4.1},{:4.1}): {:6} B ({:5.2} KB) | ratio = {:6.1}x | PSNR = {:5.2} dB | nnz={:5} ({:4.2}%) | enc={:5.1}ms dec={:4.1}ms",
        delta_i,
        delta_p,
        total_bytes,
        total_bytes as f64 / 1024.0,
        ratio,
        psnr,
        nnz,
        100.0 * nnz as f64 / (raw_bytes as f64),
        enc_ms,
        dec_ms
    );
}

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn main() {
    println!("=============================================================================================");
    println!("Verified Shannon-Optimal Codec: rANS + Order-1 Context + 2D Haar Video R-D (Native Rust)");
    println!("=============================================================================================");

    let mut rng = XorShift64(0x2026_54A0_1234_5678);

    // 1. Lossless Benchmark A: Skewed Binary Source (p = 0.90 -> H = 0.4690 bits/sym)
    let n_bin = 200_000usize;
    let bin_data: Vec<u8> = (0..n_bin)
        .map(|_| if (rng.next() % 1000) < 900 { 0u8 } else { 1u8 })
        .collect();
    let h0_bin = shannon_entropy_order0(&bin_data);
    let t0 = Instant::now();
    let (m_bin, c_bin) = encode_order0(&bin_data);
    let enc_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let d_bin = decode_order0(&m_bin, &c_bin, n_bin);
    let dec_s = t1.elapsed().as_secs_f64();
    assert_eq!(d_bin, bin_data);
    let bpb_bin = (c_bin.len() as f64 * 8.0) / (n_bin as f64);
    println!("\n1. Lossless rANS vs. Exact Shannon Entropy (100% bit-exact verified):");
    println!(
        "  Skewed binary (p=0.90, 200K syms): H0={:.4} b/s | rANS={:.4} b/s (+{:.4} b/s) | Huffman>=1.0000 b/s | enc={:.1} MB/s dec={:.1} MB/s",
        h0_bin,
        bpb_bin,
        bpb_bin - h0_bin,
        (n_bin as f64 / 1e6) / enc_s,
        (n_bin as f64 / 1e6) / dec_s
    );

    // 2. Lossless Benchmark B: Order-1 Markov Correlated Source (H0 >> H1)
    let n_mk = 150_000usize;
    let mut mk_data = Vec::with_capacity(n_mk);
    let mut cur = 0u8;
    for _ in 0..n_mk {
        let r = rng.next() % 100;
        cur = if r < 65 {
            (cur + 1) % 32
        } else if r < 85 {
            cur
        } else {
            (rng.next() % 32) as u8
        };
        mk_data.push(cur);
    }
    let h0_mk = shannon_entropy_order0(&mk_data);
    let h1_mk = shannon_entropy_order1(&mk_data);
    let (m0, c0) = encode_order0(&mk_data);
    assert_eq!(decode_order0(&m0, &c0, n_mk), mk_data);
    let (m1, c1) = encode_order1(&mk_data, 32);
    assert_eq!(decode_order1(&m1, &c1, n_mk), mk_data);
    let bpb0 = (c0.len() as f64 * 8.0) / (n_mk as f64);
    let bpb1 = (c1.len() as f64 * 8.0) / (n_mk as f64);
    println!(
        "  Order-1 Markov (32-sym, 150K)    : H0={:.4} b/s | rANS-O0={:.4} b/s | H1={:.4} b/s | rANS-O1={:.4} b/s (+{:.4} b/s)",
        h0_mk,
        bpb0,
        h1_mk,
        bpb1,
        bpb1 - h1_mk
    );

    // 3. Lossless Benchmark C: Shared-Prior ("Legal Sloot") Correlated Dataset (16 x 16 KB)
    let base_prior: Vec<u8> = (0..16_384).map(|_| (rng.next() & 0xFF) as u8).collect();
    let mut indep_bytes = 0usize;
    let mut delta_bytes = 0usize;
    for _ in 0..16 {
        let mut rec = base_prior.clone();
        // 3% random mutations per correlated record
        for b in &mut rec {
            if (rng.next() % 100) < 3 {
                *b ^= ((rng.next() % 15) + 1) as u8;
            }
        }
        let (_, ci) = encode_order0(&rec);
        indep_bytes += ci.len();
        let diff: Vec<u8> = rec.iter().zip(&base_prior).map(|(&a, &b)| a ^ b).collect();
        let (md, cd) = encode_order0(&diff);
        let dec_diff = decode_order0(&md, &cd, diff.len());
        let recon: Vec<u8> = dec_diff.iter().zip(&base_prior).map(|(&d, &b)| d ^ b).collect();
        assert_eq!(recon, rec);
        delta_bytes += cd.len();
    }
    println!(
        "  Shared-Prior (16x16KB, 3% delta) : indep={:7} B | prior(16KB)+16 deltas={:7} B (avg delta={:4} B -> {:.1}x smaller!)",
        indep_bytes,
        16_384 + delta_bytes,
        delta_bytes / 16,
        (indep_bytes as f64) / ((16_384 + delta_bytes) as f64)
    );

    // 4. Lossy Near-Sloot Video Codec Benchmark (64 frames x 128 x 128 = 1,048,576 bytes raw!)
    let vid = generate_synthetic_video(64, 128);
    println!("\n2. Near-Sloot 2D Haar + Temporal Delta + Deadzone + rANS Video Codec (1,048,576 B raw = 1,024 KB):");
    bench_video_codec(&vid, 128, 6.0, 6.0, 0.75);
    bench_video_codec(&vid, 128, 12.0, 14.0, 0.85);
    bench_video_codec(&vid, 128, 20.0, 24.0, 0.90);
    bench_video_codec(&vid, 128, 32.0, 40.0, 1.00);
}
