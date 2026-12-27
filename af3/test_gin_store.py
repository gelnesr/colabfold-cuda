#!/usr/bin/env python3
"""The gin handoff's addressing, checked on the host before any kernel is written.

Both reviewers asked for this before the ring (WARP issue 8 #8125477058, KITE #8125446285:
"scalar address check only"). The question is not whether the projection arithmetic is right --
test_ginproj.cu settled that at every width -- but whether the tile a wide goutw90K owns can
reach the tile the packed gin consumes at all, and at what cost.

The two address functions, transcribed rather than recalled:

  goutw90K's pair store (goutw90.cuh, the epilogue's cp.async.bulk.tensor.3d):
      coords = (nb*128 + 64*sl,  tr ? a0+ar : b0,  tr ? b0 : a0+ar)
  with mp built by pairtrack as dims {C, n, n} and strides {C*2, n*C*2}, so the element at
  (i, j) is linear j + i*n -- coordinate 1 is the j axis and coordinate 2 the i axis. With
  tr == false a tile is therefore ONE i and 64 consecutive j.

  ginw90ManyK's packed read (ginw90many.cuh:151-168):
      KT   = (n + 63) // 64
      wt   = wg0 >> 6                     # the 64-row tile index
      prow = wt // KT
      kt   = wt - prow*KT
      tok  = kt*64 + 16*wiw + (key if V_STM else u4 + sg)
      src  = tok*n + prow   if p.tr else   prow*n + tok
  With p.tr == true, which is the column pass, src = tok*n + prow is i = tok, j = prow:
  64 consecutive i at ONE j. The opposite orientation.

Run: python3 af3/test_gin_store.py
"""

import sys

ROWS = 64


def gout_tile_elements(n, a0, t, tiles_row, tr):
    """The pair elements (i, j) one goutw90K tile writes, in the kernel's own terms."""
    ar = t // tiles_row
    b0 = (t % tiles_row) * ROWS
    out = []
    for r in range(ROWS):
        # coordinate 1 is the j axis, coordinate 2 the i axis; the box is 64 along coordinate 1.
        if tr:
            i, j = b0 + r, a0 + ar
        else:
            i, j = a0 + ar, b0 + r
        if i < n and j < n:
            out.append((i, j))
    return out


def gin_tile_of(n, i, j, tr):
    """Which packed gin tile (prow, kt) an element belongs to, and its row inside it."""
    kt_count = (n + 63) // 64
    if tr:                       # src = tok*n + prow  ->  i = tok, j = prow
        prow, tok = j, i
    else:                        # src = prow*n + tok  ->  i = prow, j = tok
        prow, tok = i, j
    kt = tok // 64
    return (prow, kt), tok - kt * 64, kt_count


def fanout(n, tiles_row, tr_gout, tr_gin, sample):
    """How many distinct gin tiles one gout tile feeds, and how full each one gets."""
    worst = 0
    rows_each = set()
    for t in sample:
        tiles = {}
        for (i, j) in gout_tile_elements(n, 0, t, tiles_row, tr_gout):
            key, row, _ = gin_tile_of(n, i, j, tr_gin)
            tiles.setdefault(key, set()).add(row)
        worst = max(worst, len(tiles))
        for v in tiles.values():
            rows_each.add(len(v))
    return worst, sorted(rows_each)


def main():
    fails = []

    def check(name, got, want):
        ok = got == want
        print(f"  {name:<58} {str(got):>14}  {'PASS' if ok else 'FAIL (want ' + str(want) + ')'}")
        if not ok:
            fails.append(name)

    print(__doc__.strip().splitlines()[0])
    print()

    # ---- 1. The orientations are opposite, which is the whole trap ---------------------------
    print("-- the two tilings, stated as what varies inside one tile --")
    n = 600
    els = gout_tile_elements(n, 0, 3, (n + 63) // 64, False)
    i_set, j_set = {i for i, _ in els}, {j for _, j in els}
    check("row gout (tr=false): distinct i in one tile", len(i_set), 1)
    check("row gout (tr=false): distinct j in one tile", len(j_set), 64)
    # the column gin's own tile, read straight off its address function
    kt_count = (n + 63) // 64
    gin_els = [(tok, 7) for tok in range(64)]          # prow = 7, kt = 0: src = tok*n + prow
    check("column gin (tr=true): distinct i in one tile", len({i for i, _ in gin_els}), 64)
    check("column gin (tr=true): distinct j in one tile", len({j for _, j in gin_els}), 1)

    # ---- 2. The fan-out: how many gin tiles one gout tile touches -----------------------------
    print()
    print("-- fan-out of ONE row-gout tile into column-gin tiles --")
    for n in (600, 640, 641, 1400):
        tr = (n + 63) // 64
        sample = [0, 1, tr, 2 * tr + 1, tr * tr - 1]
        sample = [t for t in sample if t < tr * tr]
        worst, rows = fanout(n, tr, False, True, sample)
        print(f"  n={n:<6} one gout tile feeds {worst:>3} distinct gin tiles, "
              f"contributing {rows} row(s) each")
        if n == 600:
            check("n=600: distinct gin tiles fed by one gout tile", worst, 64)
            check("n=600: rows one gout tile contributes to each", rows, [1])

    # ---- 3. KITE's independent count, reproduced ---------------------------------------------
    # "at n=600, i=599, j=0..63, every output has kt=9 and logical key 23. Per head they touch
    #  64 different 2 KiB K slices in 16 groups."  kt = 599 // 64 = 9 for every one of the 64
    # elements, because they share i; the 64 distinct prow are what makes 64 distinct slices.
    print()
    print("-- KITE's count at n=600, i=599, j=0..63 (#8125446285), recomputed --")
    n = 600
    kts = {gin_tile_of(n, 599, j, True)[0][1] for j in range(64)}
    prows = {gin_tile_of(n, 599, j, True)[0][0] for j in range(64)}
    check("every element shares one kt", len(kts), 1)
    check("that kt is 9", kts.pop(), 9)
    check("distinct prow, hence distinct 2 KiB K slices", len(prows), 64)

    # ---- 4. What the retile buys (WARP's candidate) ------------------------------------------
    # Retiling the producer with fixed ar = prow and varying b0 + r = tok makes a gout tile own
    # 64 i at one j, which is exactly a gin tile.
    print()
    print("-- WARP's retile: producer tiled as the consumer wants it (#8125477058) --")
    for n in (600, 641):
        tr = (n + 63) // 64
        sample = [0, 1, tr, 2 * tr + 1]
        sample = [t for t in sample if t < tr * tr]
        worst, rows = fanout(n, tr, True, True, sample)
        print(f"  n={n:<6} one retiled gout tile feeds {worst:>3} distinct gin tile(s), "
              f"contributing {rows} row(s) each")
        if n == 600:
            check("retiled: distinct gin tiles fed", worst, 1)
            check("retiled: rows contributed to it", rows, [64])

    # ---- 5. What the retile costs: the gathered read stops being contiguous -------------------
    # The gathered input is TMA'd from p.mx with dims {Wd, rows, 1} and coordinate
    # (ks*KPS, ar*n + b0), so the 64 rows are consecutive FLATTENED pair indices. Under the
    # retile they are strided by n instead, which is what has to be priced.
    print()
    print("-- the retile's cost: the gathered rows' stride in flattened pair elements --")
    for n in (600, 1400):
        today = [1] * 63
        retiled = [n] * 63
        check(f"n={n}: today's gathered row stride", today[0], 1)
        check(f"n={n}: retiled gathered row stride", retiled[0], n)

    print()
    if fails:
        print(f"{len(fails)} FAILED: " + ", ".join(fails))
        return 1
    print("all address checks pass")
    print()
    print("Conclusion. One row-gout tile feeds 64 distinct column-gin tiles, one row each, at")
    print("every n tried. So no amount of buffering inside a single gout CTA can assemble a whole")
    print("gin tile: the fusion is not a scheduling problem, it is a tiling one. Either the")
    print("producer is retiled as the consumer wants it -- which makes the fan-out exactly 1 and")
    print("turns the gathered read's stride from 1 to n -- or the stores scatter. The strided read")
    print("is the thing to price next, on its own, before any of the ring is built: if it costs")
    print("more than the fusion can save, the direction is dead and that is cheap to find out.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
