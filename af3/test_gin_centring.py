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


def e4m3(x):
    """OCP e4m3fn: 1-4-3, bias 7, max finite 448, subnormals to 2^-9, round-to-nearest-even,
    saturating. The format both the shipped and the fused A operand are packed to."""
    x = np.asarray(x, dtype=np.float64)
    s = np.sign(x)
    a = np.abs(x)
    out = np.zeros_like(a)
    m = a > 0
    e = np.zeros_like(a)
    e[m] = np.floor(np.log2(a[m]))
    e = np.maximum(e, -6.0)                       # subnormals pin the exponent at 2^-6
    q = np.round(a / np.exp2(e - 3.0)) * np.exp2(e - 3.0)
    # a mantissa rounding up past 1.111 lands on the next exponent; settle it once
    e2 = np.maximum(np.where(q > 0, np.floor(np.log2(np.maximum(q, 1e-300))), e), -6.0)
    q = np.round(a / np.exp2(e2 - 3.0)) * np.exp2(e2 - 3.0)
    out[m] = np.minimum(q, 448.0)[m]
    return s * out


def test_e4m3_emulator():
    """The quantizer the next test leans on, against hand-checked values."""
    cases = [(1.0, 1.0), (448.0, 448.0), (500.0, 448.0), (-500.0, -448.0),
             (2.0 ** -9, 2.0 ** -9), (1.0 + 1 / 1024, 1.0), (1.125, 1.125), (0.0, 0.0)]
    ok = all(abs(float(e4m3(v)) - w) < 1e-12 for v, w in cases)
    return check("e4m3 emulator matches hand-checked values", ok, "incl. saturation and sub-ulp")


def test_fused_quantization_is_no_worse():
    """The fused A operand must not cost accuracy against the shipped one.

    The shipped column projection packs the fully normalized value -- mean 0, unit variance, gamma
    and beta applied -- times 16, which lands it squarely in e4m3's good range. WARP's per-block
    form factors r OUT of the MMA, so the fused operand is the bare (x - m_b), whose scale is
    whatever the residual's happens to be and is not known until the row is finished.

    The fix is a per-row, per-block scale that is a POWER OF TWO, and it is worth being precise
    about why, because the obvious reason is wrong: it is NOT for precision. e4m3 is a floating
    point format with a 4-bit exponent, so a power-of-two rescale is exactly free and changes no
    result at all -- measured, not assumed: with ordinary row magnitudes the scaled and unscaled
    arms below agree to every digit printed.

    What it buys is RANGE. e4m3 saturates at 448 and flushes below 2^-9, so a fixed scale costs
    everything on a row whose residual is far from unit size. The unscaled arm uses the shipped
    kernel's constant 1/16, which is right for a normalized value and wrong for a bare residual,
    and the row magnitudes below span 2^-20 to 2^20 to make the point land. Within the normal
    range the scale is free; outside it, it is the difference between an answer and a zero.
    """
    rng = np.random.default_rng(7)
    rows = []
    worst_ratio = 0.0
    no_scale_ratio = np.inf
    for C, cp in [(256, 256), (320, 384), (384, 384), (448, 512), (512, 512)]:
        acc_ship, acc_fuse, acc_flat = [], [], []
        for _ in range(5):
            mag = np.exp2(rng.uniform(-20, 20, (64, 1)))   # rows spanning 2^-20 .. 2^20
            x = rng.normal(0, 1, (64, C)) * mag
            g = rng.normal(1, 0.2, C)
            b = rng.normal(0, 0.2, C)
            W = e4m3(rng.normal(0, 0.05, (C, 512)) * 8) / 8      # the weights are e4m3 too
            bl = blocks(C, cp)
            m = x.mean(1, keepdims=True)
            v = (x * x).mean(1, keepdims=True) - m * m
            r = 1.0 / np.sqrt(np.maximum(v, 0) + EPS)
            ref = finite(((x - m) * r * g) @ W + b @ W)

            ship = finite((e4m3(((x - m) * r * g + b) * 16.0) / 16.0) @ W)

            T = g[:, None] * W
            G = T.sum(0)
            Bv = b @ W

            def fused(power_of_two_scale):
                acc = np.zeros_like(ref)
                mb = {}
                for bi, (s0, n) in enumerate(bl):
                    xb = x[:, s0:s0 + n]
                    mb[bi] = xb.mean(1)
                    d = xb - mb[bi][:, None]
                    if power_of_two_scale:
                        mx = np.abs(d).max(1, keepdims=True)
                        mx[mx == 0] = 1.0
                        sc = np.exp2(np.ceil(np.log2(mx / 448.0)))
                    else:
                        sc = np.full((d.shape[0], 1), 1.0 / 16.0)   # the shipped constant, misapplied
                    acc += (e4m3(d / sc) * sc) @ T[s0:s0 + n]
                for bi, (s0, n) in enumerate(bl):
                    if bi == 0:
                        continue
                    H = T[s0:s0 + n].sum(0) - (n / C) * G
                    acc += (mb[bi] - mb[0])[:, None] * H
                return finite(r * acc + Bv)

            # per-row relative error: a single global max would be owned by the largest row
            den = np.abs(ref).max(1, keepdims=True)
            rel = lambda y: float((np.abs(y - ref) / den).max())
            acc_ship.append(rel(ship))
            acc_fuse.append(rel(fused(True)))
            acc_flat.append(rel(fused(False)))
        s_, f_, n_ = np.mean(acc_ship), np.mean(acc_fuse), np.mean(acc_flat)
        rows.append((C, s_, f_, n_))
        worst_ratio = max(worst_ratio, f_ / s_)
        no_scale_ratio = min(no_scale_ratio, n_ / s_)

    for C, s_, f_, n_ in rows:
        print(f"        C={C:<5} shipped {s_:.3e}   fused {f_:.3e}   fixed 1/16 scale {n_:.3e}")
    return check("the fused e4m3 operand is no worse than the shipped one",
                 worst_ratio < 1.25 and no_scale_ratio > 10.0,
                 f"worst fused/shipped {worst_ratio:.2f}x, fixed scale at least {no_scale_ratio:.0f}x worse")


def test_scale_must_be_per_block():
    """A single per-row scale is not safe, and a zero-range first block is why.

    This chooses the kernel's structure, so it is worth stating what is at stake. With ONE scale
    for the whole row, all NBLK column blocks are packed at the same factor and the gin phase is a
    single straight wgmma chain -- NBLK chunk128s8 calls into one accumulator, one scale applied in
    the epilogue, no drains. With a PER-BLOCK scale the accumulator has to be drained and rescaled
    between blocks.

    The single scale would have to come from block 0, the only block whose spread is known when
    block 0 is packed. KITE's zero-range case (issue 8 #8123937609) is exactly the configuration
    that breaks: if block 0 is constant its spread is zero, its power-of-two scale underflows, and
    every later block saturates.

    The drains cost (NBLK-1) * 64 extra f32 operations a thread an output block against roughly
    8,192 MACs -- about 1.5% -- which is not worth an answer that collapses on a flat block.
    """
    rng = np.random.default_rng(31)
    C, cp = 384, 384
    bl = blocks(C, cp)
    x = rng.normal(0, 1, (64, C)) * 4.0
    x[:, 0:128] = 7.5                      # block 0 has zero range
    g = rng.normal(1, 0.2, C)
    b = rng.normal(0, 0.2, C)
    W = e4m3(rng.normal(0, 0.05, (C, 512)) * 8) / 8
    m = x.mean(1, keepdims=True)
    v = (x * x).mean(1, keepdims=True) - m * m
    r = 1.0 / np.sqrt(np.maximum(v, 0) + EPS)
    ref = finite(((x - m) * r * g) @ W + b @ W)
    T = g[:, None] * W
    G = T.sum(0)
    mb, d = {}, {}
    for bi, (s0, n) in enumerate(bl):
        mb[bi] = x[:, s0:s0 + n].mean(1)
        d[bi] = x[:, s0:s0 + n] - mb[bi][:, None]
    corr = sum((mb[bi] - mb[0])[:, None] * (T[s0:s0 + n].sum(0) - (n / C) * G)
               for bi, (s0, n) in enumerate(bl) if bi)
    p2 = lambda a: np.exp2(np.ceil(np.log2(np.maximum(a, 1e-300) / 448.0)))

    acc_pb = np.zeros_like(ref)
    for bi, (s0, n) in enumerate(bl):
        sc = p2(np.abs(d[bi]).max(1, keepdims=True))
        sc[sc == 0] = 1.0
        acc_pb += (e4m3(d[bi] / sc) * sc) @ T[s0:s0 + n]

    sc0 = p2(np.abs(d[0]).max(1, keepdims=True))     # underflows: block 0 is flat
    acc_one = np.zeros_like(ref)
    for bi, (s0, n) in enumerate(bl):
        acc_one += (e4m3(d[bi] / sc0) * sc0) @ T[s0:s0 + n]

    den = np.abs(ref).max(1, keepdims=True)
    e_pb = float((np.abs(finite(r * (acc_pb + corr) + b @ W) - ref) / den).max())
    e_one = float((np.abs(finite(r * (acc_one + corr) + b @ W) - ref) / den).max())
    return check("the e4m3 scale is per block, not one per row", e_pb < 0.1 and e_one > 0.5,
                 f"per-block {e_pb:.3e}, single scale from a flat block 0 {e_one:.3e}")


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
        test_e4m3_emulator(),
        test_fused_quantization_is_no_worse(),
        test_scale_must_be_per_block(),
    ]
    n = sum(results)
    print(f"\n{n}/{len(results)} passed")
    raise SystemExit(0 if n == len(results) else 1)
