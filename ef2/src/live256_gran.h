#pragma once
// 128-unit live granularity on Hopper's 256-channel pair transition (liveunits.cuh): the live units of each layer rounded up to a
// multiple of 128 and run by one runtime-width (TIK=0) specialization of transIn90HaccK, goutTrans256SRK, transIn90SRK and transIn90K,
// instead of to 512 or 1,024. TIK=512 and TIK=1,024 are unchanged. Protenix-2's trunk keeps 20 to 1,024 units a layer (--approx: 20,
// 58, 86, 98, 100 in the early blocks, 547 to 1,004 in blocks 22 to 29), so its layers shrink: 37,888 units in all -> 31,232.
// Protenix-2, H100 SXM, --approx=2, 10 recycles, 5 samples, 200 steps, warm calls, off/on/on/off on one build each:
//   8-bit:  400 tokens 1,341 -> 1,330 ms (-0.8%), 1,000 tokens 6,758 -> 6,681 (-1.1%); trunk -1.2%, -1.3%
//   16-bit (--no-fp8): 400 tokens 1,816 -> 1,792 ms (-1.3%), 1,000 tokens 10,189 -> 10,065 (-1.2%); trunk -1.6%, -1.3%
// The kept units change (dropped ones carry at most eps() of any output channel's energy), so the bytes do too: pLDDT 93.43 -> 93.47 at
// 400, 90.58 -> 90.49 at 1,000 (8-bit); 92.95 -> 92.94, 90.41 -> 90.39 (16-bit). Models with no dead unit (ESMFold2, Chai-1,
// IntelliFold-2, ...) never take the runtime width.
// --define=LF_LIVE_UNITS_256_GRAN=0: rounds to 512 or 1,024 as before.
#ifndef LF_LIVE_UNITS_256_GRAN
#define LF_LIVE_UNITS_256_GRAN 1
#endif
