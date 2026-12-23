# python3 dev/probes/gridbias8.py bias_*.bin   (dumps: f16 grid bias, int32 header n, stride, heads, tr)
# gridbias8.py: how much accuracy an 8-bit grid bias loses, on f16 grid bias tensors dumped from Mol-1 (by a local, experiment-only hook that wrote the buffer flash90 reads).
# Bias layout: header int32 n, stride, heads, tr; then f16 [heads][n (query)][stride (key)], keys past n unused.
# The --fp8 --approx path stores bias * log2(e) (the kernel uses exp2), so softmax over keys is 2^(b - max).
# Methods: plain e4m3 with one power-of-two scale per tensor; row-centred (b - rowmax, which softmax ignores) e4m3 with a
# power-of-two scale per query row; row-centred uint8 with a linear scale per query row.
import sys
import numpy as np

def e4m3(x):
    # round to the nearest e4m3 value (3 mantissa bits, max 448, subnormals below 2^-6), saturating
    x = np.clip(x, -448.0, 448.0)
    a = np.abs(x)
    e = np.floor(np.log2(np.maximum(a, 2.0 ** -9)))
    e = np.maximum(e, -6.0)
    q = 2.0 ** (e - 3)
    return np.sign(x) * np.round(a / q) * q

def p2(m):  # largest power of two with m * s <= 448
    return np.where(m > 0, 2.0 ** np.floor(np.log2(448.0 / np.maximum(m, 1e-30))), 1.0)

def stats(name, b, bq, mask):
    err = (bq - b)[mask]
    # softmax over keys in base 2 (the bias is already in log2 units)
    def sm(z):
        z = np.where(mask, z, -np.inf)
        z = z - z.max(axis=-1, keepdims=True)
        w = np.exp2(z)
        return w / w.sum(axis=-1, keepdims=True)
    p, pq = sm(b), sm(bq)
    tv = 0.5 * np.abs(p - pq).sum(axis=-1)
    print(f"  {name:28s} |logit err| mean {np.abs(err).mean() / np.log2(np.e):.4f} max {np.abs(err).max() / np.log2(np.e):.4f} (nats)"
          f"   softmax TV mean {tv.mean():.4f} p99 {np.quantile(tv, 0.99):.4f} max {tv.max():.4f}")

for fn in sys.argv[1:]:
    raw = open(fn, "rb").read()
    n, stride, heads, tr = np.frombuffer(raw[:16], dtype=np.int32)
    b = np.frombuffer(raw[16:], dtype=np.float16).astype(np.float64).reshape(heads, n, stride)[:, :, :n]
    mask = np.ones_like(b, dtype=bool)
    print(f"{fn}: n {n} heads {heads} tr {tr}; bias range [{b.min():.2f}, {b.max():.2f}] (log2 units), "
          f"row spread mean {(b.max(-1) - b.min(-1)).mean():.2f}")
    s = p2(np.abs(b).max())
    stats("plain e4m3, tensor scale", b, e4m3(b * s) / s, mask)
    c = b - b.max(axis=-1, keepdims=True)
    sr = p2(np.abs(c).max(axis=-1, keepdims=True))
    stats("centred e4m3, row scale", c, e4m3(c * sr) / sr, mask)
    lo = c.min(axis=-1, keepdims=True)
    step = np.where(lo < 0, -lo / 255.0, 1.0)
    stats("centred uint8, row scale", c, np.round(c / step) * step, mask)
    # f16 itself vs f32 truth is unknown here; for scale, the error of rounding the f16 bias to bf16:
    bb = (b.astype(np.float32).view(np.uint32) + 0x8000 & 0xFFFF0000).view(np.float32).astype(np.float64)
    stats("(reference: bf16 rounding)", b, bb, mask)
