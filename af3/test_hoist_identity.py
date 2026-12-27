#!/usr/bin/env python3
"""Stage 2, round 2: the row-mean case PLUMB asked for, and WARP's per-block centring.

Round 1 (issue 8 #8123802097) scored three CENTRED distributions and found hoisting cost no
accuracy. PLUMB's point: none of them tests a row with a large mean, which is exactly where the
hoisted form should lose - the mean fills the e4m3 range and is cancelled only afterwards.

Four paths, all against a float64 LN-then-matmul reference:

  A  shipped     e4m3 of the NORMALISED values            (what ginw90ManyK does today)
  B  hoisted     e4m3 of the RAW pair, per-block scale    (round 1's path B)
  P  PLUMB shift e4m3 of (x - m0), m0 = block 0's mean
  W  WARP centre e4m3 of (x_b - m_b), per-block mean, with the H correction

WARP's identity, re-derived here so the code is not trusting the post:

  y = r*sum_c (x_c - mean) T[c] + B,        T = gamma*W,  B = sum_c beta_c W[c]
  sum_c (x_c-mean)T = sum_b [ sum_{c in b}(x_c - m_b)T + (m_b - mean) S_b ],  S_b = sum_{c in b} T
  mean = sum_b (n_b/C) m_b
     =>  sum_b (m_b - mean) S_b = sum_b m_b H_b,   H_b = S_b - (n_b/C) G,  G = sum_b S_b
  sum_b H_b = G - G = 0
     =>  = sum_{b != L} (m_b - m_L) H_b     for ANY choice of L

The last line is why this is order-independent: L is any block, so BOUS reversing the visit order
on odd k cannot change the result (KITE, #8123812254).
"""
import numpy as np

np.seterr(all="ignore")
E4M3_MAX = 448.0


def to_e4m3(x):
    x = np.asarray(x, dtype=np.float64)
    s = np.sign(x)
    a = np.abs(x)
    out = np.zeros_like(a)
    sub = a < 2.0 ** -6
    out[sub] = np.round(a[sub] / 2.0 ** -9) * 2.0 ** -9
    nor = ~sub
    an = np.maximum(a[nor], 2.0 ** -9)
    e = np.clip(np.floor(np.log2(an)), -6, 8)
    step = 2.0 ** (e - 3)
    out[nor] = np.round(an / step) * step
    return s * np.minimum(out, E4M3_MAX)


def blocks(C):
    return [(b * 128, min((b + 1) * 128, C)) for b in range((C + 127) // 128)]


def pack_scaled(xb):
    """Per-block, per-row scale so the block's largest magnitude lands near e4m3's top."""
    s = np.abs(xb).max(axis=1, keepdims=True)
    s = np.where(s > 0, s / 256.0, 1.0)
    return to_e4m3(xb / s), s


def run(C, N, nrows, offset, seed):
    r = np.random.default_rng(seed)
    X = (r.standard_normal((nrows, C)) + offset).astype(np.float64)
    gamma = r.standard_normal(C) * 0.3 + 1.0
    beta = r.standard_normal(C) * 0.1
    W = r.standard_normal((C, N)) / np.sqrt(C)

    mean = X.mean(axis=1, keepdims=True)
    var = (X * X).mean(axis=1, keepdims=True) - mean * mean
    rr = 1.0 / np.sqrt(np.maximum(var, 0.0) + 1e-5)
    REF = ((X - mean) * rr * gamma + beta) @ W

    T = gamma[:, None] * W
    Tq = to_e4m3(T)
    G = T.sum(axis=0)
    B = (beta[:, None] * W).sum(axis=0)
    bl = blocks(C)

    # A: shipped
    GOT_A = (to_e4m3((X - mean) * rr * gamma + beta).astype(np.float32)
             @ to_e4m3(W).astype(np.float32)).astype(np.float64)

    # B: hoisted, raw pair
    acc = np.zeros((nrows, N), np.float32)
    for lo, hi in bl:
        xq, s = pack_scaled(X[:, lo:hi])
        acc += (xq.astype(np.float32) @ Tq[lo:hi].astype(np.float32)) * s.astype(np.float32)
    GOT_B = rr * acc + (-mean * rr) * G + B

    # P: PLUMB's shift by block 0's mean
    m0 = X[:, bl[0][0]:bl[0][1]].mean(axis=1, keepdims=True)
    acc = np.zeros((nrows, N), np.float32)
    for lo, hi in bl:
        xq, s = pack_scaled(X[:, lo:hi] - m0)
        acc += (xq.astype(np.float32) @ Tq[lo:hi].astype(np.float32)) * s.astype(np.float32)
    GOT_P = rr * acc + (-mean * rr + rr * m0) * G + B

    # W: WARP's per-block centring with the H correction
    mb = [X[:, lo:hi].mean(axis=1, keepdims=True) for lo, hi in bl]
    H = [T[lo:hi].sum(axis=0) - ((hi - lo) / C) * G for lo, hi in bl]
    L = len(bl) - 1
    acc = np.zeros((nrows, N), np.float32)
    for i, (lo, hi) in enumerate(bl):
        xq, s = pack_scaled(X[:, lo:hi] - mb[i])
        acc += (xq.astype(np.float32) @ Tq[lo:hi].astype(np.float32)) * s.astype(np.float32)
    corr = np.zeros((nrows, N), np.float64)
    for i in range(len(bl)):
        if i != L:
            corr += (mb[i] - mb[L]) * H[i]
    GOT_W = rr * (acc + corr) + B

    def e(g):
        d = np.abs(g - REF)
        sc = max(np.abs(REF).mean(), 1e-30)
        return d.mean() / sc

    return e(GOT_A), e(GOT_B), e(GOT_P), e(GOT_W)


print("mean relative error vs a float64 LN-then-matmul reference")
print("x = offset + N(0,1); offset is in units of the row sd, so it IS mean/spread\n")
hdr = f"{'C':>5} {'offset':>7} | {'A shipped':>11} | {'B hoisted':>11} | {'P +shift m0':>12} | {'W +block centre':>16}"
print(hdr); print("-" * len(hdr))
for C in (256, 320, 512):
    for off in (0, 1, 4, 16, 64):
        a, b, p, w = run(C, 128, 64, off, seed=1234 + C + off)
        mark = ""
        if b > 3 * a: mark = "   <- hoisted loses"
        print(f"{C:>5} {off:>7} | {a:>11.3e} | {b:>11.3e} | {p:>12.3e} | {w:>16.3e}{mark}")
    print()
