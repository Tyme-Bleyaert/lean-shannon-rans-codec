#!/usr/bin/env python3
"""
Python Reference Benchmark: Verified rANS + Order-1 + 2D Haar Video vs. zlib/bz2/lzma
(lean-shannon-rans-codec)
"""

import bz2
import lzma
import math
import random
import zlib

PROB_BITS = 12
PROB_SCALE = 1 << PROB_BITS
RANS_L = 1 << 16


def build_model(counts):
    total = sum(counts)
    active = [i for i, c in enumerate(counts) if c > 0]
    freq = [0] * len(counts)
    for i in active:
        freq[i] = max(1, (counts[i] * PROB_SCALE) // total)
    s = sum(freq)
    while s > PROB_SCALE:
        best = max(active, key=lambda i: freq[i])
        freq[best] -= 1
        s -= 1
    while s < PROB_SCALE:
        best = max(active, key=lambda i: counts[i])
        freq[best] += 1
        s += 1
    cum = [0] * len(counts)
    sym_of = [0] * PROB_SCALE
    acc = 0
    for i, f in enumerate(freq):
        cum[i] = acc
        for r in range(acc, acc + f):
            sym_of[r] = i
        acc += f
    return freq, cum, sym_of


def rans_encode(data, model):
    freq, cum, _ = model
    x = RANS_L
    words = []
    for s in reversed(data):
        f = freq[s]
        c = cum[s]
        x_max = ((RANS_L >> PROB_BITS) << 16) * f
        while x >= x_max:
            words.append(x & 0xFFFF)
            x >>= 16
        x = ((x // f) << PROB_BITS) + c + (x % f)
    out = bytearray(x.to_bytes(4, "little"))
    for w in reversed(words):
        out.extend(w.to_bytes(2, "little"))
    return bytes(out)


def rans_decode(buf, model, length):
    freq, cum, sym_of = model
    x = int.from_bytes(buf[:4], "little")
    pos = 4
    out = bytearray(length)
    mask = PROB_SCALE - 1
    for i in range(length):
        slot = x & mask
        s = sym_of[slot]
        out[i] = s
        x = freq[s] * (x >> PROB_BITS) + (slot - cum[s])
        while x < RANS_L and pos + 2 <= len(buf):
            w = int.from_bytes(buf[pos : pos + 2], "little")
            pos += 2
            x = (x << 16) | w
    return bytes(out)


def shannon_h0(data):
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    n = len(data)
    return -sum((c / n) * math.log2(c / n) for c in counts if c > 0)


def main():
    print("=" * 86)
    print("Python Reference Benchmark: Verified rANS vs. Shannon Entropy, zlib, bz2, lzma")
    print("=" * 86)
    rng = random.Random(2026)

    # 1. Skewed binary (p=0.90)
    n = 100_000
    skew = bytes(0 if rng.random() < 0.90 else 1 for _ in range(n))
    h0 = shannon_h0(skew)
    counts = [0] * 256
    for b in skew:
        counts[b] += 1
    model = build_model(counts)
    enc = rans_encode(skew, model)
    dec = rans_decode(enc, model, n)
    assert dec == skew
    print(f"\n1. Skewed Binary Source (p=0.90, {n:,d} symbols, exact H0 = {h0:.4f} bits/sym):")
    print(f"  Verified rANS : {len(enc):6,d} B ({len(enc)*8/n:.4f} b/sym, overhead +{len(enc)*8/n - h0:.4f} b/sym)")
    print(f"  zlib -9       : {len(zlib.compress(skew, 9)):6,d} B ({len(zlib.compress(skew, 9))*8/n:.4f} b/sym)")
    print(f"  bz2  -9       : {len(bz2.compress(skew, 9)):6,d} B ({len(bz2.compress(skew, 9))*8/n:.4f} b/sym)")
    print(f"  lzma -6       : {len(lzma.compress(skew, preset=6)):6,d} B ({len(lzma.compress(skew, preset=6))*8/n:.4f} b/sym)")

    # 2. Raw 1 MB synthetic video baseline (same generator as Rust codec!)
    frames, w = 64, 128
    raw = bytearray()
    for t in range(frames):
        cx1 = 40.0 + 48.0 * math.sin(t * 0.08)
        cy1 = 64.0 + 30.0 * math.cos(t * 0.11)
        cx2 = 85.0 - 35.0 * math.cos(t * 0.06)
        cy2 = 50.0 + 35.0 * math.sin(t * 0.09)
        for y in range(w):
            for x in range(w):
                bg = 35.0 + 0.55 * x + 0.45 * y + 12.0 * math.sin((x + t * 0.5) * 0.04)
                d1 = (x - cx1) ** 2 + (y - cy1) ** 2
                s1 = 115.0 * math.exp(-d1 / 420.0)
                d2 = (x - cx2) ** 2 + (y - cy2) ** 2
                s2 = 95.0 * math.exp(-d2 / 320.0)
                raw.append(int(round(min(255.0, max(0.0, bg + s1 + s2)))))
    raw_bytes = bytes(raw)
    print(f"\n2. Lossless Baselines on 1,048,576-byte Synthetic Video (64 frames x 128x128):")
    print(f"  Raw video     : {len(raw_bytes):9,d} B (1024.0 KB)")
    print(f"  zlib -9       : {len(zlib.compress(raw_bytes, 9)):9,d} B ({len(raw_bytes)/len(zlib.compress(raw_bytes, 9)):.1f}x)")
    print(f"  bz2  -9       : {len(bz2.compress(raw_bytes, 9)):9,d} B ({len(raw_bytes)/len(bz2.compress(raw_bytes, 9)):.1f}x)")
    print(f"  lzma -6       : {len(lzma.compress(raw_bytes, preset=6)):9,d} B ({len(raw_bytes)/len(lzma.compress(raw_bytes, preset=6)):.1f}x)")


if __name__ == "__main__":
    main()
