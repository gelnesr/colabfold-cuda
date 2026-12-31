# ktrace — CUPTI activity kernel tracer

A ~160-line `LD_PRELOAD` shim that records every kernel launch from CUPTI
*activity* records. It reads no performance counters, so it works where `ncu`
fails with `ERR_NVGPUCTRPERM` and needs no added privileges.

## Build and run

```bash
g++ -O2 -fPIC -shared -o libktrace.so dev/genie/ktrace.cpp \
    -I/usr/local/cuda/targets/x86_64-linux/include \
    -L/usr/local/cuda/targets/x86_64-linux/lib -lcupti

KT_OUT=k.csv KT_RAW=k.raw.csv LD_PRELOAD=./libktrace.so \
  ./cf-af3 in,in,in --bundle=... --family=openbind0 \
  --recycles=10 --samples=5 --steps=200 --seed=1 --approx=2 --spatt --out=a,b,c
```

| variable | meaning |
|---|---|
| `KT_OUT` | per-kernel aggregate CSV |
| `KT_RAW` | one row per launch: `start_ns,end_ns,stream,kernel` |
| `KT_SMS` | SM count for the `waves` column (default 132) |

Kernel names are mangled; pipe through `c++filt`. The **full template
specialization is preserved**, which is what makes this able to answer
"did that switch change the launched specialization?" when the output bytes are
identical by design.

## Reading it

`KT_OUT` is sorted by total time:

```
ms,share_pct,calls,us_per_call,ctaMin,ctaMax,block,regs,smem,waves,kernel
```

`waves` is `ctaMax / KT_SMS` and is only a hint: it ignores how many CTAs are
co-resident per SM, so a kernel with `waves > 1` but a small register and shared
-memory footprint may still be fully resident. Check `regs` and `smem` before
concluding anything about occupancy.

**For overlap, use `KT_RAW`, not the header.** Sort by `start_ns`, split the
timeline wherever the gap exceeds a few ms to isolate one warm call, then within
that single call compare the sum of `end-start` against the union of the spans.
`sum/union` is the mean number of kernels resident at once. Dividing a summed
kernel time from one run by a wall time from another run does not measure this.

Example, OB0 `--approx=2 --spatt`, 200 tokens, one H100 SXM, one warm call:

```
span 351.5 ms   sum 414.3 ms   union 257.6 ms   sum/union 1.608   streams 60
```

Profiling inflates the span, so treat `span` and `idle_pct` as relative between
arms rather than absolute.
