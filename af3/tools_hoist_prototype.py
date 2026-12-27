#!/usr/bin/env python3
"""Cheap host prototype of the stage-2 hoisting identity, no GPU.

Question it answers: the identity

    qkvg[j] = sum_c LN(x_c) W[c][j]  ==  r*A[j] + nmr*G[j] + B[j],
    A[j] = sum_c x_c (gamma_c W[c][j]),  G[j] = sum_c gamma_c W[c][j],  B[j] = sum_c beta_c W[c][j]

is exact in real arithmetic. In fp8 it is NOT the same computation, because the shipped path packs
NORMALISED values to e4m3 (a tame range) while the hoisted path packs RAW pair values (a wide one).
So: is hoisted + per-block e4m3 scaling as accurate as the shipped e4m3-on-normalised path?

Reference is float64 LN-then-matmul. Both candidate paths are scored against it.
"""
import numpy as np

np.seterr(all="ignore")

rng = np.random.default_rng(7)

# ---- e4m3 (OCP e4m3fn, as cvt.rn.satfinite.e4m3x2.f32 produces) ----------------------------
# 1 sign, 4 exp (bias 7), 3 mantissa, no inf, max finite 448, subnormals to 2^-9.
E4M3_MAX = 448.0

def to_e4m3(x):
    """Round-to-nearest-even to e4m3, saturating to +-448. Vectorised."""
    x = np.asarray(x, dtype=np.float64)
    s = np.sign(x)
    a = np.abs(x)
    out = np.zeros_like(a)
    # subnormal region: exponent 0 -> step 2^-9
    sub = a < 2.0 ** -6
    out[sub] = np.round(a[sub] / 2.0 ** -9) * 2.0 ** -9
    # normal region: 3 mantissa bits at the value's own binade
    nor = ~sub
    an = np.maximum(a[nor], 2.0 ** -9)      # guard log2(0); anything this small is subnormal anyway
    e = np.floor(np.log2(an))
    e = np.clip(e, -6, 8)
    step = 2.0 ** (e - 3)
    q = np.round(an / step) * step
    out[nor] = q
    out = np.minimum(out, E4M3_MAX)
    return s * out

def rel_err(got, ref):
    d = np.abs(got - ref)
    scale = np.maximum(np.abs(ref).mean(), 1e-30)
    return d.mean() / scale, d.max() / scale


def run(C, N, nrows, dist, scale, seed):
    r = np.random.default_rng(seed)
    NBLK = (C + 127) // 128

    if dist == "normal":
        X = r.standard_normal((nrows, C)) * scale
    elif dist == "heavy":                       # a few channels much larger: the realistic worry
        X = r.standard_normal((nrows, C)) * scale
        hot = r.choice(C, size=max(1, C // 32), replace=False)
        X[:, hot] *= 40.0
    elif dist == "drift":                       # per-block magnitude drift across the row
        X = r.standard_normal((nrows, C)) * scale
        for b in range(NBLK):
            X[:, b * 128:(b + 1) * 128] *= 10.0 ** (b - NBLK / 2)
    X = X.astype(np.float64)

    gamma = (r.standard_normal(C) * 0.3 + 1.0)
    beta = r.standard_normal(C) * 0.1
    W = r.standard_normal((C, N)) / np.sqrt(C)

    # ---- float64 reference: LayerNorm, then matmul ----------------------------------------
    mean = X.mean(axis=1, keepdims=True)
    var = (X * X).mean(axis=1, keepdims=True) - mean * mean
    rr = 1.0 / np.sqrt(np.maximum(var, 0.0) + 1e-5)
    LN = (X - mean) * rr * gamma + beta
    REF = LN @ W

    # ---- path A: SHIPPED. e4m3 the normalised values, e4m3 the weight, accumulate f32 -----
    # ginw90ManyK scales by 16 before packing (invQ/invK/invG undo it downstream); that is a
    # pure exponent shift in e4m3 and does not change the mantissa, so it is omitted here.
    A_act = to_e4m3(LN)
    A_w = to_e4m3(W)
    GOT_A = (A_act.astype(np.float32) @ A_w.astype(np.float32)).astype(np.float64)

    # ---- path B: HOISTED. e4m3 the RAW pair per block with a per-block scale --------------
    GW = gamma[:, None] * W                     # the pre-scaled weight, per layer
    G = GW.sum(axis=0)                          # row-independent
    B = (beta[:, None] * W).sum(axis=0)         # row-independent
    GW_q = to_e4m3(GW)

    Aacc = np.zeros((nrows, N), dtype=np.float32)
    for b in range(NBLK):
        sl = slice(b * 128, min((b + 1) * 128, C))
        xb = X[:, sl]
        if xb.shape[1] == 0:
            continue
        # per-block, per-row scale so the block's largest magnitude lands at e4m3's top binade
        s = np.abs(xb).max(axis=1, keepdims=True)
        s = np.where(s > 0, s / 256.0, 1.0)
        xq = to_e4m3(xb / s)
        Aacc += (xq.astype(np.float32) @ GW_q[sl].astype(np.float32)) * s.astype(np.float32)
    nmr = (-mean * rr)
    GOT_B = (rr * Aacc + nmr * G + B)

    # ---- path C: HOISTED but with NO per-block scale, to show the scale is load-bearing ---
    Cacc = np.zeros((nrows, N), dtype=np.float32)
    for b in range(NBLK):
        sl = slice(b * 128, min((b + 1) * 128, C))
        if X[:, sl].shape[1] == 0:
            continue
        Cacc += to_e4m3(X[:, sl]).astype(np.float32) @ GW_q[sl].astype(np.float32)
    GOT_C = (rr * Cacc + nmr * G + B)

    # ---- path D: the identity in float64, no quantisation at all: is the ALGEBRA right? ---
    GOT_D = rr * (X @ GW) + nmr * G + B

    return (rel_err(GOT_D, REF), rel_err(GOT_A, REF), rel_err(GOT_B, REF), rel_err(GOT_C, REF))


print("mean / max relative error against a float64 LN-then-matmul reference\n")
hdr = f"{'C':>4} {'dist':>7} {'scale':>7} | {'identity f64':>22} | {'A shipped e4m3':>22} | {'B hoisted +scale':>22} | {'C hoisted no scale':>22}"
print(hdr)
print("-" * len(hdr))
for C in (128, 256, 320, 512):
    for dist in ("normal", "heavy", "drift"):
        for scale in (1.0, 64.0):
            d, a, b, c = run(C, 128, 64, dist, scale, seed=hash((C, dist, scale)) & 0xffff)
            f = lambda t: f"{t[0]:.2e} / {t[1]:.2e}"
            print(f"{C:>4} {dist:>7} {scale:>7.0f} | {f(d):>22} | {f(a):>22} | {f(b):>22} | {f(c):>22}")
