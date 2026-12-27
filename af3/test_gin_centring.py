#!/usr/bin/env python3
"""Numerical contract for the wide fused gin projection. No GPU, no build.

The fused kernel folds the column projection (ginw90ManyK) into the wide row projection
(goutw90K). Doing that means LayerNorming a pair row that is produced one 128-channel block at a
time, so the global mean is not available when the early blocks are centred. The fix is a
per-block form, and this file pins the four things that form can silently get wrong. Each test is
a property with a closed-form answer, so a failure says which assumption broke rather than only
that a number moved.

Run: python3 af3/test_gin_centring.py
"""

import numpy as np
import warnings

# Apple's Accelerate BLAS raises the FP divide-by-zero flag on any float64 matmul, including one
# of all ones, and numpy surfaces that as a RuntimeWarning. It is a flag artifact, not a value:
# every result below is asserted finite explicitly, so silencing it cannot hide a real NaN.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


def finite(a):
    assert np.isfinite(a).all(), "non-finite value in the reference arithmetic"
    return a


C_WIDE = 384
EPS = 1e-5
BLK = 128


def bf16(x):
    """Round-to-nearest-even to bfloat16, which is what the pair is stored as."""
    a = np.asarray(x, dtype=np.float32).copy()
    u = a.view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) & 0xFFFF0000).view(np.float32)


def blocks(C, cp):
    """(start, live width) per 128-channel block, padded up to cp.

    The live width matters: C=320 pads to CP=384, so the last block carries 64 real channels and
    64 zeros. Dividing by 128 there is the padded-tail bug.
    """
    return [(s, min(BLK, C - s)) for s in range(0, cp, BLK)]


def direct(x, gamma, beta, W):
    """LayerNorm then project, in float64. The reference."""
    x = x.astype(np.float64)
    m = x.mean(1, keepdims=True)
    v = (x * x).mean(1, keepdims=True) - m * m
    r = 1.0 / np.sqrt(np.maximum(v, 0) + EPS)
    return finite(((x - m) * r * gamma) @ W + (beta @ W))


def per_block(x, gamma, beta, W, cp, L, skip_zero_range=False, pad_divide=False):
    """WARP's per-block centring (issue 8 #8123904506), the form the kernel implements.

        T   = gamma * W                     per-layer constant
        G   = sum_c T[c]
        H_b = sum_{c in b} T[c] - (n_b/C) G         sum_b H_b == 0
        y   = r * [ sum_b (x_b - m_b) T_b + sum_{b != L} (m_b - m_L) H_b ] + beta @ W

    L is the block whose mean is subtracted out. Because sum_b H_b is zero the answer does not
    depend on it, and `test_block_order_independence` is what holds that to account: a logical
    last block can arrive first, and under BOUS the visit order reverses on odd k.
    """
    x = x.astype(np.float64)
    C = x.shape[1]
    T = gamma[:, None] * W
    G = T.sum(0)

    # Moments come from the whole row, exactly as the stored pair's would.
    m = x.mean(1, keepdims=True)
    v = (x * x).mean(1, keepdims=True) - m * m
    r = 1.0 / np.sqrt(np.maximum(v, 0) + EPS)

    acc = np.zeros((x.shape[0], W.shape[1]), dtype=np.float64)
    mb, Hb = {}, {}
    for b, (s, n) in enumerate(blocks(C, cp)):
        xb = x[:, s:s + n]
        div = BLK if pad_divide else n
        if skip_zero_range and np.allclose(xb.max(1), xb.min(1)):
            # The bug this models is skipping the block OUTRIGHT. Leaving out only the centred
            # matmul would change nothing -- (xb - m_b) is identically zero for a zero-range
            # block, which is exactly why the early exit looks safe. What it actually drops is the
            # block's m_b H_b term, contributed below.
            continue
        mb[b] = xb.sum(1) / div                 # pad_divide is the bug this file pins
        Tb = T[s:s + n]
        Hb[b] = Tb.sum(0) - (n / C) * G
        acc += (xb - mb[b][:, None]) @ Tb

    ref = L if L in mb else next(iter(mb))
    for b in mb:
        if b == ref:
            continue
        acc += (mb[b] - mb[ref])[:, None] * Hb[b]

    return finite(r * acc + (beta @ W))


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    return ok


def test_identity():
    """The per-block form must equal LayerNorm-then-project to float64 round-off."""
    rng = np.random.default_rng(0)
    bad = []
    for C, cp in [(256, 256), (320, 384), (384, 384), (448, 512), (512, 512)]:
        x = rng.normal(0, 1, (64, C))
        g = rng.normal(1, 0.2, C)
        b = rng.normal(0, 0.2, C)
        W = rng.normal(0, 0.05, (C, 4 * C))
        ref = direct(x, g, b, W)
        got = per_block(x, g, b, W, cp, L=0)
        e = np.abs(ref - got).max() / max(np.abs(ref).max(), 1e-30)
        if e > 1e-12:
            bad.append((C, e))
    return check("per-block centring == LayerNorm then project", not bad, str(bad))


def test_block_order_independence():
    """Any block may be L. sum_b H_b == 0 is what makes that true, so check it directly too."""
    rng = np.random.default_rng(1)
    C, cp = 320, 384
    x = rng.normal(0, 1, (64, C))
    g = rng.normal(1, 0.2, C)
    b = rng.normal(0, 0.2, C)
    W = rng.normal(0, 0.05, (C, 4 * C))
    outs = [per_block(x, g, b, W, cp, L=L) for L in range(len(blocks(C, cp)))]
    spread = max(np.abs(o - outs[0]).max() for o in outs) / max(np.abs(outs[0]).max(), 1e-30)

    T = g[:, None] * W
    G = T.sum(0)
    H = sum(T[s:s + n].sum(0) - (n / C) * G for s, n in blocks(C, cp))
    return check("answer is independent of which block is L", spread < 1e-12,
                 f"spread {spread:.2e}, max|sum_b H_b| {np.abs(H).max():.2e}")


def test_zero_range_block_must_not_be_skipped():
    """A block where every channel is equal still contributes, through m_b H_b.

    KITE, issue 8 #8123937609. The whole point of the per-block form is that a block's mean enters
    the answer even when nothing inside the block varies, so an "all equal, nothing to do" early
    exit silently drops a real term.
    """
    rng = np.random.default_rng(2)
    C, cp = 320, 384
    x = rng.normal(0, 1, (64, C))
    x[:, 128:256] = 3.5                    # one block with zero range
    g = np.ones(C)
    b = np.zeros(C)
    W = rng.normal(0, 0.05, (C, 4 * C))
    ref = direct(x, g, b, W)
    good = per_block(x, g, b, W, cp, L=0)
    bad = per_block(x, g, b, W, cp, L=0, skip_zero_range=True)
    e_good = np.abs(ref - good).max() / np.abs(ref).max()
    e_bad = np.abs(ref - bad).max() / np.abs(ref).max()
    return check("a zero-range block still contributes via m_b H_b",
                 e_good < 1e-12 and e_bad > 1e-3, f"kept {e_good:.2e}, skipped {e_bad:.2e}")


def test_padded_tail_uses_live_width():
    """C=320 pads to 384: the last block has 64 live channels. Dividing by 128 is wrong."""
    rng = np.random.default_rng(3)
    C, cp = 320, 384
    x = rng.normal(0, 1, (64, C))
    g = np.ones(C)
    b = np.zeros(C)
    W = rng.normal(0, 0.05, (C, 4 * C))
    ref = direct(x, g, b, W)
    good = per_block(x, g, b, W, cp, L=0)
    bad = per_block(x, g, b, W, cp, L=0, pad_divide=True)
    e_good = np.abs(ref - good).max() / np.abs(ref).max()
    e_bad = np.abs(ref - bad).max() / np.abs(ref).max()
    return check("the padded tail divides by its live width, not 128",
                 e_good < 1e-12 and e_bad > 1e-3, f"live {e_good:.2e}, padded {e_bad:.2e}")


def test_e4m3_source_is_the_stored_bf16():
    """The centred operand must be packed from the STORED bf16, not the f32 accumulator.

    KITE, issue 8 #8124397306, both cases reproduced to the digit. ginw90ManyK reads this pair
    back from global where it is bf16 and normalizes what it finds there, so forwarding the
    unrounded accumulator would normalize values the separate kernel never sees.

    C=384, every stored residual 1, alpha = gamma = 1, biases and beta zero. Alternating
    +/- 1/1024 in the final 128 channels is below half an ulp at 1.0 (ulp = 2^-8), so every stored
    value is exactly 1 and the correct answer is identically zero. Forwarding the unrounded values
    against the stored moments gives rsqrt(1e-5)/1024 instead.
    """
    s = np.where(np.arange(BLK) % 2 == 0, 1.0, -1.0)
    W = np.zeros(C_WIDE, dtype=np.float64)
    W[256:] = s / 128.0
    ok = True

    for inc, expect in [(1 / 1024.0, 0.0), (1 / 128.0, 1.418228)]:
        xr = np.ones(C_WIDE, dtype=np.float32)
        xr[256:] = 1.0 + s * inc
        xs = bf16(xr)
        m = xs.astype(np.float64).mean()
        v = (xs.astype(np.float64) ** 2).mean() - m * m
        r = 1.0 / np.sqrt(max(v, 0) + EPS)
        stored = float(((xs.astype(np.float64) - m) * r) @ W)
        forwarded = float(((xr.astype(np.float64) - m) * r) @ W)
        ok &= abs(stored - expect) < 1e-5
        if inc == 1 / 1024.0:
            # the sub-ulp case: stored is exactly zero, forwarded is not
            ok &= bool(np.all(xs[256:] == 1.0))
            ok &= abs(forwarded - (1.0 / np.sqrt(EPS)) / 1024.0) < 1e-5
            ok &= abs(forwarded - 0.308816) < 1e-5
        else:
            # the positive control: large enough to survive rounding, both paths agree
            ok &= abs(forwarded - stored) < 1e-12
            ok &= abs(stored - 1.41823) < 1e-4
    return check("the e4m3 operand is sourced from the stored bf16", ok,
                 "sub-ulp 0 vs 0.308816, control 1.41823")


if __name__ == "__main__":
    print("gin per-block centring contract (no GPU)\n")
    results = [
        test_identity(),
        test_block_order_independence(),
        test_zero_range_block_must_not_be_skipped(),
        test_padded_tail_uses_live_width(),
        test_e4m3_source_is_the_stored_bf16(),
    ]
    n = sum(results)
    print(f"\n{n}/{len(results)} passed")
    raise SystemExit(0 if n == len(results) else 1)
