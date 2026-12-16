// The pair list and pair kernel: 8-atom groups against atom lists (full lists, no Newton's third law).
//
// Layout. Atoms are binned into xy COLUMNS (col nm wide, 0.45 measured best), sorted by z inside a column, and each column is padded to a
// multiple of 8 slots, so a GROUP (8 consecutive slots) never straddles two columns and is compact: ~0.35 nm across.
// Padding slots hold no atom (valid = 0) and are never listed.
//
// Lists. A group lists every real atom within cutoff + skin of any of its atoms (half: of later groups, or later in its
// own), with an INTERACT byte per entry: bit k says the group's k-th atom is within reach of this one and is not an
// exception with it (nor itself). (Sorting each group's entries by that byte, so a warp's lanes share patterns, cost 22 us
// a rebuild and made the pair kernel slower, 56 -> 61 us on DHFR.)
// Measured on DHFR (numpy, omm/ref): 35% of the evaluated slots are real pairs, against 6-9% for 32x32 cluster
// tiles in any ordering.
//
// Entries. entry = slot << 7 | code: code = (sx+3)*15 + (sy+2)*3 + (sz+1) names the periodic image of j that is near the
// group (j + sx a + sy b + sz c), found once at build, so the kernel adds instead of wrapping every pair (3 adds for 3
// muls, 3 roundings and 3 FMAs on the pipe the kernel is bound by). (sx runs -3..3 and sy -2..2: in a triclinic box the image
// is OpenMM's z-then-y-then-x reduction, whose x step can be three boxes and y step two from slots in the fractional cell.)
//
// Columns, slots and boxes are in fractional coordinates (f: r = f_x a + f_y b + f_z c; a rectangular box's are its
// own scaled): a column is a range of (f_x, f_y), a slot's position is in the cell (each f in [0, 1)), and z - which
// only c has - is the column's sort; a periodic shift is then an index shift along one axis, a triclinic box's too.
//
// Kernel (groupForcesT). A HALF list - each pair once: a group lists only atoms of later groups, and its own later atoms.
// One warp a group; lane l takes entries l, l+32, ... and walks the group's atoms from shared memory (a broadcast), so
// j's force stays in the lane and is added once an entry; the group's forces sum across the warp once at the end.
#pragma once
#include <type_traits>
#include "shortrange.cuh"     // PairConsts, PC, horner, wrap
#include "allpairs.cuh"       // (the non-periodic fallback, inside groupForcesT)
#ifndef OMM_GS
#define OMM_GS 8
#endif

namespace omm {

constexpr int GS = OMM_GS;         // atoms a group
#if OMM_GS > 8
typedef uint16_t Mask;            // an entry's interact bits: one a group atom
#else
typedef uint8_t Mask;
#endif
constexpr int LCAP = 1536;        // list entries a group at least (the room is set from the system's density: Nonbonded::setSkins;
                                  // a fold past it fails loudly)
constexpr int EXG = 16;           // (group, mask) pairs of exception partners a slot holds (slotExclusions)

// column key: column id in the high 16 bits (65536 columns: a box ~115 nm square at 0.45 nm), z quantised in the low 16
// (L/65536: it orders a column's atoms, and finds its gaps - layoutColumns - to picometres)
__global__ void columnKeys(int n, const float4* pos, int ncx, int ncy, float colwx, float colwy, unsigned* key, int* idx, int* colCount) {
    colwx = PC.colw[0]; colwy = PC.colw[1];   // (the arguments are the box's at capture)
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    float4 p = pos[i];
    float3 f = fractional(p.x, p.y, p.z); f.x -= floorf(f.x); f.y -= floorf(f.y); f.z -= floorf(f.z);
    int cx = min(ncx - 1, max(0, (int)(f.x * ncx))), cy = min(ncy - 1, max(0, (int)(f.y * ncy)));
    int col = cx * ncy + cy;
    unsigned zq = min(65535u, (unsigned)(f.z * 65536.f));
    key[i] = ((unsigned)col << 16) | zq; idx[i] = i;
    atomicAdd(&colCount[col], 1);
}
// the slot order without a radix sort: atoms counted into columns (columnKeys), scattered by column (an atomic cursor a
// column), then each column sorted by z in shared memory by rank (a column holds ~150 atoms). cub's 32-bit radix sort
// was 4 passes of ~14 us on 23,558 keys.
__global__ void scatterByColumn(int n, const unsigned* key, const int* colStart, int* cursor, unsigned* bkey, int* border) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned k = key[i]; int col = (int)(k >> 16);
    int at = colStart[col] + atomicAdd(&cursor[col], 1);
    bkey[at] = k; border[at] = i;
}
constexpr int COLMAX = 2048;   // (a column's atoms, sorted in shared memory: 16 KB)
__global__ void sortColumns(const int* colStart, const int* colCount, const unsigned* bkey, const int* border, unsigned* skey, int* order, int* overflow, int* good) {
    __shared__ unsigned k[COLMAX]; __shared__ int o[COLMAX];
    const int col = blockIdx.x, s0 = colStart[col], m = colCount[col];
    if (m > COLMAX) { if (threadIdx.x == 0) { atomicMax(overflow, 200000 + m); good[0] = 0; good[1] = 1; } return; }   // (the layout not taken: layoutCommit)
    for (int i = threadIdx.x; i < m; i += blockDim.x) { k[i] = bkey[s0 + i]; o[i] = border[s0 + i]; }
    __syncthreads();
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        unsigned ki = k[i]; int oi = o[i], r = 0;
        for (int j = 0; j < m; j++) { unsigned kj = k[j]; r += (kj < ki) || (kj == ki && o[j] < oi); }
        skey[s0 + r] = ki; order[s0 + r] = oi;
    }
}
// each column's slots: its z-sorted atoms in groups of GS, a group closed early at a gap - the next atom more than ZGAP above
// the last, or more than ZSPAN above the group's first (a group across a gap in the column - water either side of a small
// void - was 4 nm tall on ApoA1 and 10 on STMV, and the tallest group sets how far every group's list search reaches in
// z; closing on span alone, at 0.8 nm, split ordinary groups too and cost DHFR's pair kernel 3%). A thread a column:
// slotOff[s], each sorted atom's slot in its column, and padded[col], the column's slots (a multiple of GS).
constexpr float ZGAP = 0.6f, ZSPAN = 1.5f;
__global__ void layoutColumns(int ncols, const int* colStart, const int* count, const unsigned* skey, float zscale, int* padded, int* slotOff) {
    zscale = PC.L[2] * (1.f / 65536.f);   // (the argument is the box's at capture)
    int col = blockIdx.x * blockDim.x + threadIdx.x; if (col >= ncols) return;
    int off = 0, k = 0; float z0 = 0.f, zp = 0.f;
    for (int s8 = colStart[col], e = s8 + count[col]; s8 < e; s8 += 8) {   // (the keys 8 at a time: one at a time, each iteration waited for its own)
        unsigned ky[8];
#pragma unroll
        for (int a = 0; a < 8; a++) ky[a] = s8 + a < e ? skey[s8 + a] : 0u;
#pragma unroll
        for (int a = 0; a < 8; a++) {
            const int s = s8 + a; if (s >= e) break;
            const float z = (ky[a] & 0xFFFFu) * zscale;
            if (k == GS) k = 0;
            else if (k > 0 && (z - zp > ZGAP || z - z0 > ZSPAN)) { off += GS - k; k = 0; }
            if (k == 0) z0 = z;
            zp = z; slotOff[s] = off++; k++;
        }
    }
    padded[col] = (off + GS - 1) & ~(GS - 1);
}
__global__ void columnEnds(int ncols, const int* start, const int* padded, int* end, int maxSlots, int* overflow, int* good) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= ncols) return;
    end[i] = start[i] + padded[i];
    if (end[i] > maxSlots) { atomicMax(overflow, 500000); end[i] = maxSlots; good[0] = 0; good[1] = 1; }   // (the layout not taken: layoutCommit)
}
// slot of each sorted atom: its column's padded start + its place in the column's layout (layoutColumns)
// A rebuild is computed into scratch (the keys, the columns' padded starts and ends) and taken - the slots cleared and
// placed - only if it fits: a column past what its sort takes, or the slots past their room, leave good 0 and the old
// layout in place (good[1] set: the evaluation relists from it), until the host builds the engine for the new one. (Inside a graph -
// a re-sort omm's integrator replays - nothing else could see it before the forces.)
__global__ void layoutCommit(int ncols, int maxSlots, const int* good, const int* startN, const int* endN, int* start, int* end,
                             int* slotAtom, float4* spos, float2* slj, float* sc6, unsigned* maxHz, unsigned* driftBits, int* work) {
    if (!*good) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ncols) { start[i] = startN[i]; end[i] = endN[i]; }
    if (i < maxSlots) { slotAtom[i] = -1; spos[i] = make_float4(0.f, 0.f, 0.f, 0.f); slj[i] = make_float2(0.f, 0.f); if (sc6) sc6[i] = 0.f; }
    if (i == 0) { *maxHz = 0; *driftBits = 0; work[0] = work[1] = 0; }
}
__global__ void placeSlots(int n, const unsigned* skey, const int* order, const int* slotOff, const int* colPadStart, int maxSlots,
                           const float4* pos, const float2* lj, float4* spos, float2* slj, int* inv, int* slotAtom, const int* when = nullptr) {
    if (when && !*when) return;
    int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= n) return;
    int col = (int)(skey[s] >> 16), slot = colPadStart[col] + slotOff[s];
    if (slot >= maxSlots) return;     // columnEnds raised the overflow
    int i = order[s]; float4 p = pos[i];
    const float3 f = fractional(p.x, p.y, p.z), t = lattice(floorf(f.x), floorf(f.y), floorf(f.z));   // (into the cell)
    p.x -= t.x; p.y -= t.y; p.z -= t.z;
    spos[slot] = p; slj[slot] = lj[i]; inv[i] = slot; slotAtom[slot] = i;
}
// group boxes over the real atoms (centre, half extent); a group straddling the box edge is unwrapped against its first
// (and the largest half-extent in z into *maxHz, for buildLists' z window; with sortZ, the centres' z at the re-sort -
// wrapped, and monotonic along a column, which is what buildLists searches)
// ...and each slot's build record, brec: its position and half skin (negative: no atom) - one load where the list build
// read the slot's atom, position and half skin from three arrays
struct GBox { float4 c, h; };   // a group's box: centre (w < 0: no atoms) and half extent - one record, one sector, where the list's search read two arrays
__global__ void groupBoxes(int ngroups, const float4* spos, const int* slotAtom, const float* shalf, float4* brec, GBox* gb,
                           const int* when, unsigned* maxHz, float* sortZ, int* govf = nullptr) {
    if (when && !*when) return;
    int g = blockIdx.x * blockDim.x + threadIdx.x; if (g >= ngroups) return;
    if (govf) { govf[g] = 0; if (g == 0) govf[ngroups] = 0; }   // (a new list: no group overflowed yet)
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f}, x0[3]; bool first = true;
    int at[GS]; float4 ps[GS]; float hs[GS];   // (every load first: with a slot's stores between them, each waited for the one before)
#pragma unroll
    for (int a = 0; a < GS; a++) { const int s = g * GS + a; at[a] = slotAtom[s]; ps[a] = spos[s]; hs[a] = shalf[s]; }
#pragma unroll
    for (int a = 0; a < GS; a++) {
        int s = g * GS + a; if (at[a] < 0) { brec[s] = make_float4(0.f, 0.f, 0.f, -1.f); continue; }
        float4 p = ps[a]; float x[3] = {p.x, p.y, p.z};
        brec[s] = make_float4(p.x, p.y, p.z, hs[a]);
        if (first) { x0[0] = x[0]; x0[1] = x[1]; x0[2] = x[2]; first = false; }
        float d[3] = {x[0] - x0[0], x[1] - x0[1], x[2] - x0[2]}; wrap3(d[0], d[1], d[2]);
        for (int k = 0; k < 3; k++) { float v = x0[k] + d[k]; lo[k] = fminf(lo[k], v); hi[k] = fmaxf(hi[k], v); }
    }
    if (first) { gb[g].c = make_float4(0, 0, 0, -1); gb[g].h = make_float4(0, 0, 0, 0); if (sortZ) sortZ[g] = 3.4e38f; return; }   // an empty group
    gb[g].c = make_float4(0.5f * (lo[0] + hi[0]), 0.5f * (lo[1] + hi[1]), 0.5f * (lo[2] + hi[2]), 1);
    gb[g].h = make_float4(0.5f * (hi[0] - lo[0]), 0.5f * (hi[1] - lo[1]), 0.5f * (hi[2] - lo[2]), 0);
    atomicMax(maxHz, __float_as_uint(0.5f * (hi[2] - lo[2])));
    if (sortZ) { float z = 0.5f * (lo[2] + hi[2]); sortZ[g] = z - PC.L[2] * floorf(z * PC.invL[2]); }
}
__global__ void slotHalfSkin(int n, const int* inv, const float* halfSkin, float* shalf, const int* when = nullptr) {
    if (when && !*when) return;
    int a = blockIdx.x * blockDim.x + threadIdx.x; if (a < n) shalf[inv[a]] = halfSkin[a];
}
// at the re-sort, each column's z bins: zbin[col * NZB + b] = the first group of the column whose sortZ >= b L / NZB, so
// a search for a z is one lookup and a step or two, not a binary search of dependent loads
constexpr int NZB = 32;
__global__ void columnZBins(int ncols, const int* colPadStart, const int* colPadEnd, const float* sortZ, int* zbin, const int* when = nullptr) {
    if (when && !*when) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= ncols * NZB) return;
    const int col = i / NZB, b = i % NZB, g0 = colPadStart[col] / GS, g1 = colPadEnd[col] / GS;
    const float z = b * PC.L[2] / NZB;
    int a = g0, e = g1; while (a < e) { int mid = (a + e) >> 1; if (sortZ[mid] >= z) e = mid; else a = mid + 1; }
    zbin[i] = a;
}

// one warp a group, two levels: (1) the neighbouring columns' GROUP boxes, a lane a group, against this group's box -
// the groups in reach go to a shared-memory list; (2) those groups' atoms, 4 groups x 8 atoms a pass, each atom against
// the group's 8 atoms: an entry, with its interact byte, for every atom within reach of one of them. (Walking every atom
// of a 9x9 neighbourhood of columns, even with a binary search of each column's z range, was ~200-240 us on DHFR.)
constexpr int BW = 4, GCAP = 1024;           // warps a block; candidate groups a warp
// PH: 1 the candidate groups only (into gcand / gnc), 2 the atoms only (from them). Two kernels, not one: in one, each
// warp's phase-1 latency (binary searches, box loads) and phase-2 latency (the candidates' atoms) were served in series at
// half occupancy (~245 us on ApoA1, where phase 1 alone is ~34).
template <int PH>
__global__ void __launch_bounds__(BW * 32) buildLists(int* gcand, int* gnc, int ngroups, int ncx, int ncy, float colwx, float colwy, float reach, float rc,
                           const float* shalf, const unsigned* driftBits, const unsigned* maxHz,
                           const float* sortZ, const int* zbin, const GBox* gb,
                           const int* colPadStart, const int* colPadEnd, const float4* spos, const float4* brec, const int* slotAtom, const int* inv,
                           const int* exStart, const int* exSlot, const int2* exGroup, const unsigned long long* exBloom,
                           int* list, Mask* lexcl, int* llen, int* overflow, bool half,
                           const int* when, unsigned long long* counter, int* work, int* govf = nullptr) {
    // (govf: a group whose candidates or list overflowed its room - its pairs computed directly, groupForcesT - with the
    // list of them after the groups (govf[ngroups] the count, then the groups) and the room it wanted (govf[2 ngroups + 1]:
    // the host grows the list at a check). Cleared at each build: groupBoxes)
    if (when && !*when) return;
    colwx = PC.colw[0]; colwy = PC.colw[1]; reach = PC.reach;   // (the arguments are the box's and skins' at capture)
    if (PH == 2 && counter && blockIdx.x == 0 && threadIdx.x == 0) *counter += 1;
    // the column search widened by the largest drift of any atom since the atoms were sorted into columns
    const float slack = __uint_as_float(*driftBits);
    __shared__ float4 gp[BW][GS];   // the group's atoms, w: the cutoff and the atom's half skin
    __shared__ int rEnd[BW][32], rS0[BW][32], rN0[BW][32], rS1[BW][32];   // phase 1: each lane's runs, packed
    __shared__ float4 cbuf[PH == 2 ? BW : 1][64]; __shared__ int cent[PH == 2 ? BW : 1][64];   // phase 2: the atoms past the box test, waiting for a whole warp of them
    // the candidate groups live in global memory (gcand), written by phase 1 and read by phase 2: in shared memory they
    // were 16 KB a block and held the build's occupancy down
    const int wl = threadIdx.x >> 5, l = threadIdx.x & 31;
    // with work, a warp takes the next group from a counter (*work, zeroed before the launch) and the grid is as many blocks
    // as the device holds: a step with nothing to rebuild retires a few hundred blocks, not one a four groups (~60 us a step
    // on STMV), and a rebuild stays balanced (a fixed group a warp, a grid's width apart, was 11 us slower on ApoA1).
    // Without (a grid the device holds at once anyway: the counter only costs, 4 us a step on DHFR), a group a warp.
    bool once = false;
    for (;;) {
    int g = 0;
    if (work) { if (l == 0) g = atomicAdd(work, 1); g = __shfl_sync(0xffffffffu, g, 0); }
    else { if (once) break; once = true; g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; }
    if (g >= ngroups) break;
    __syncwarp();
    int* candG = gcand + (size_t)g * GCAP;
    float4 c = gb[g].c, h = gb[g].h;
    if (c.w < 0) { if (l == 0) { llen[g] = 0; gnc[g] = 0; } continue; }
    if (l < GS) { const float4 b = brec[g * GS + l]; gp[wl][l] = b.w >= 0.f ? make_float4(b.x, b.y, b.z, rc + b.w) : make_float4(1e30f, 1e30f, 1e30f, 0.f); }
    __syncwarp();
    const float r2max = reach * reach;
    int nc = 0;
    if (PH == 1) {
    // the box's reach in fractional x and y: the sphere's, and the group box's corners (a triclinic box's f_x moves with
    // y and z too)
    const float rfx = (reach + slack) * PC.gfx + h.x * PC.invL[0] + h.y * fabsf(PC.m10) + h.z * fabsf(PC.m20), rfy = (reach + slack) * PC.gfy + h.y * PC.invL[1] + h.z * fabsf(PC.m21);
    int mx = (int)ceilf(rfx * ncx) + 1, my = (int)ceilf(rfy * ncy) + 1;   // columns either side worth visiting
    float3 fc = fractional(c.x, c.y, c.z); fc.x -= floorf(fc.x); fc.y -= floorf(fc.y);
    int ccx = min(ncx - 1, max(0, (int)(fc.x * ncx))), ccy = min(ncy - 1, max(0, (int)(fc.y * ncy)));
    // phase 1, a lane a neighbouring column: its groups run in z order (slots are z-sorted in a column at the re-sort,
    // and groups are 8 consecutive slots), so the groups whose z can reach this box are one or two runs - found by binary
    // search on the group centres (padded by the largest half-extent and the drift) - and only those are box-tested.
    // (A warp walking 81 columns one by one, testing every group of each, was most of the build.)
    // (each column once: a reach spanning the box takes all of them - a small box's; capping the reach at (n - 1) / 2
    // columns a side left an even count's opposite column unvisited, a 2 nm box's pairs one column apart across it)
    const int sidex = min(2 * mx + 1, ncx), sidey = min(2 * my + 1, ncy), ncand = sidex * sidey;
    const int x0 = 2 * mx + 1 >= ncx ? 0 : ccx - mx, y0 = 2 * my + 1 >= ncy ? 0 : ccy - my;
    const float invSidey = 1.f / sidey;
    // a group within reach now has its centre within reach + both half-heights of ours, and its centre at the re-sort
    // within that plus its drift since (sortZ is the re-sort's: monotonic along the column, unlike the centres now)
    const float zreach = reach + h.z + __uint_as_float(*maxHz) + slack;
    for (int c0 = 0; c0 < ncand; c0 += 32) {
        int ci = c0 + l, found = 0, qs[2] = {0, 0}, qe[2] = {0, 0};
        int col = -1;
        if (ci < ncand) {
            const int qx = (int)((ci + 0.5f) * invSidey);   // (ci / sidey: exact for these few hundred, without an integer division a lane a pass)
            int cx = x0 + qx, cy = y0 + ci - qx * sidey;
            cx += cx < 0 ? ncx : (cx >= ncx ? -ncx : 0); cy += cy < 0 ? ncy : (cy >= ncy ? -ncy : 0);
            bool near;
            if (!PC.tric) {   // (a rectangular box: the column against the box as a circle in x y)
                float rx = (cx + 0.5f) * colwx, ry = (cy + 0.5f) * colwy;
                float dx = fmaxf(0.f, fabsf(wrap(rx - c.x, 0)) - h.x - 0.5f * colwx - slack), dy = fmaxf(0.f, fabsf(wrap(ry - c.y, 1)) - h.y - 0.5f * colwy - slack);
                near = dx * dx + dy * dy < r2max;
            } else {          // (triclinic: in fractional x and y, a rectangle)
                const float ux = (cx + 0.5f) / ncx - fc.x, uy = (cy + 0.5f) / ncy - fc.y;
                near = fabsf(ux - rintf(ux)) - 0.5f / ncx < rfx && fabsf(uy - rintf(uy)) - 0.5f / ncy < rfy;
            }
            if (near) {
                col = cx * ncy + cy;
                int g0 = colPadStart[col] / GS, g1 = colPadEnd[col] / GS;
                if (!half || g1 > g) {   // (a half list takes groups from g on: a column that ends before it has none, and is not searched)
                auto lower = [&](float z) {       // the bin's first group, then forward to the first at or past z
                    int bb = min(NZB - 1, max(0, (int)(z * PC.invL[2] * NZB)));
                    int a = zbin[col * NZB + bb];
                    while (a < g1 && sortZ[a] < z) a++;
                    return a;
                };
                float lo = c.z - zreach, hi = c.z + zreach;
                if (hi - lo >= PC.L[2]) { qs[0] = g0; qe[0] = g1; found = 1; }
                else {
                    float a_ = lo - PC.L[2] * floorf(lo * PC.invL[2]), b_ = hi - PC.L[2] * floorf(hi * PC.invL[2]);
                    if (a_ <= b_) { qs[0] = lower(a_); qe[0] = lower(b_); found = 1; }
                    else { qs[0] = g0; qe[0] = lower(b_); qs[1] = lower(a_); qe[1] = g1; found = 2; }
                }
                }
            }
        }
        // a half list wants only groups from g on: clamp the runs (half of every run is otherwise tested and thrown away)
        if (half) for (int rr = 0; rr < 2; rr++) { qs[rr] = max(qs[rr], g); qe[rr] = max(qe[rr], qs[rr]); }
        // the warp's runs packed end to end, 32 groups a pass whatever their lengths (a lane walking its own runs ran
        // every pass as long as the longest run, with most lanes idle)
        const int n0 = found > 0 ? qe[0] - qs[0] : 0, n1 = found > 1 ? qe[1] - qs[1] : 0;
        int inc = n0 + n1;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, inc, o); if (l >= o) inc += v; }
        const int all = __shfl_sync(0xffffffffu, inc, 31);
        __syncwarp();
        rEnd[wl][l] = inc; rS0[wl][l] = qs[0]; rN0[wl][l] = n0; rS1[wl][l] = qs[1];
        __syncwarp();
        // (a pass's boxes are asked for a pass early, into the registers the pass in hand is not reading - as phase 2's atoms)
        auto look = [&](const int base, int& qq, bool& has, GBox& rec) {
            const int i = base + l; has = i < all; qq = 0;
            if (has) {
                int o = 0;                                     // the lane whose runs hold item i: the first end past i
#pragma unroll
                for (int step = 16; step; step >>= 1) if (rEnd[wl][o + step - 1] <= i) o += step;
                const int off = i - (o ? rEnd[wl][o - 1] : 0), k0 = rN0[wl][o];
                qq = off < k0 ? rS0[wl][o] + off : rS1[wl][o] + off - k0;
            }
            rec.c = __ldg(&gb[qq].c); rec.h = __ldg(&gb[qq].h);
        };
        auto test = [&](const int qq, const bool has, const GBox& rec) {
            bool keep = false;
            const float4 d = rec.c, e = rec.h;
            if (has && d.w >= 0) {
                float ux = d.x - c.x, uy = d.y - c.y, uz = d.z - c.z; wrap3(ux, uy, uz);
                float ex = fmaxf(0.f, fabsf(ux) - h.x - e.x), ey = fmaxf(0.f, fabsf(uy) - h.y - e.y), ez = fmaxf(0.f, fabsf(uz) - h.z - e.z);
                keep = ex * ex + ey * ey + ez * ez < r2max;
            }
            unsigned b = __ballot_sync(0xffffffffu, keep);
            if (keep) { int at = nc + __popc(b & ((1u << l) - 1)); if (at < GCAP) candG[at] = qq; }
            nc += __popc(b);
        };
        int qA, qB; bool hA, hB; GBox rA, rB;
        if (all > 0) look(0, qA, hA, rA);
        for (int base = 0; base < all; base += 64) {
            look(base + 32, qB, hB, rB); test(qA, hA, rA);
            if (base + 32 < all) { look(base + 64, qA, hA, rA); test(qB, hB, rB); }
        }
        __syncwarp();
    }
    if (nc > GCAP) { if (l == 0) { if (atomicExch(govf + g, 1) == 0) govf[ngroups + 1 + atomicAdd(govf + ngroups, 1)] = g; } nc = GCAP; }
    __syncwarp();
    if (l == 0) gnc[g] = nc;
    continue;
    } else {
        nc = gnc[g];
    }
    // phase 2, software-pipelined two passes deep: a pass's candidate groups are loaded two passes before it and its atoms'
    // records (position, half skin, validity; the exception filter) one pass before, and none of them is looked at until
    // its own pass - a pass's loads have the pass before to arrive in. (Loaded one pass ahead but tested for validity
    // where they were loaded, the warp waited on them there: a quarter of the kernel's samples.) Past the last candidate
    // the loads repeat it (in the cache) and the lanes are off.
    int count = 0;
    if (nc == 0) { if (l == 0) llen[g] = 0; continue; }
    constexpr int GPP = 32 / GS;       // candidate groups a pass (a lane an atom)
    const int sub = l & (GS - 1), gq = l / GS;
    const unsigned long long gbit = 1ull << (g & 63);
    int* const lg = list + (size_t)g * PC.lcap; Mask* const mg = lexcl + (size_t)g * PC.lcap; const int room = PC.lcap;
    unsigned sN = (unsigned)__ldg(candG + min(gq, nc - 1)) * GS + sub;
    int cN = __ldg(candG + min(GPP + gq, nc - 1));
    float4 pN = __ldg(brec + sN); unsigned long long bN = __ldg(exBloom + sN);
    // (two sets of registers, a pass loading into the one it is not reading: with one, the compiler moved the record just
    // asked for into the current pass's registers at once, and the warp waited there - 16% of the kernel's samples)
    unsigned sM = 0; float4 pM = pN; unsigned long long bM = 0;
    // two stages, the atoms that pass the first packed into whole warps for the second (cbuf, cent: 4 in 10 candidate atoms
    // are out of reach of the group's box, and a warp ran the 8 tests and what follows for the lanes that were not):
    // (1) the atom's image and the box test, into the buffer; (2) from the buffer, 32 at a time, the 8 tests, the
    // exceptions and the entry. The order - by candidate, then atom - is kept.
    // a group whose box, widened by the reach, lies inside the cell (and the slots' drift out of it since the sort): an
    // atom within reach of it is there as it stands - no image to look for (most groups of a large box)
    const float rin = reach + slack;
    const bool inner = !PC.tric && c.x - h.x > rin && c.x + h.x + rin < PC.L[0] && c.y - h.y > rin && c.y + h.y + rin < PC.L[1] && c.z - h.z > rin && c.z + h.z + rin < PC.L[2];
    int fill = 0, head = 0;
    auto stage2 = [&](const int nv) {
        bool keep = false; uint32_t im = 0; int ent = 0;
        if (l < nv) {
            const float4 p = cbuf[wl][(head + l) & 63]; ent = cent[wl][(head + l) & 63];
            const float hj = fabsf(p.w);
            const unsigned s = (unsigned)ent >> 7;
            const bool mayEx = __float_as_uint(p.w) >> 31;   // (the filter: a partner's group might be this one)
            const int4* eg = reinterpret_cast<const int4*>(exGroup + (size_t)s * EXG);
            int4 v0 = make_int4(-1, 0, -1, 0); if (mayEx) v0 = __ldg(eg);   // (asked for before the tests, read after them)
#pragma unroll
            for (int a = 0; a < GS; a++) {
                float4 q = gp[wl][a];
                float dx = q.x - p.x, dy = q.y - p.y, dz = q.z - p.z;
                const float rr = q.w + hj;                 // the pair's reach: the cutoff and both half skins
                if (dx * dx + dy * dy + dz * dz < rr * rr) im |= 1u << a;
            }
            if (im) {
                uint32_t e = 0;
                if (s / GS == (unsigned)g) e |= half ? ((2u << (s % GS)) - 1) : (1u << (s % GS));   // itself (half: and every i after it)
                if (mayEx) {
                    if (v0.x == -2) {   // (more partners' groups than the table holds: its partners walked)
                        const int at = slotAtom[s];
                        for (int k = exStart[at], k1 = exStart[at + 1]; k < k1; k++) { const int ps = exSlot[k]; if (ps / GS == g) e |= 1u << (ps % GS); }
                    } else {
#pragma unroll
                    for (int t = 0; t < EXG / 2; t++) {
                        const int4 v = t ? __ldg(eg + t) : v0;
                        if (v.x == g) e |= (uint32_t)v.y;
                        if (v.z == g) e |= (uint32_t)v.w;
                        if (v.z < 0) break;
                    }
                    }
                }
                im &= ~(uint32_t)e;
                keep = im != 0;
            }
        }
        const unsigned b = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            const int at = count + __popc(b & ((1u << l) - 1));
            if (at < room) { lg[at] = ent; mg[at] = (Mask)im; }
        }
        count += __popc(b);
    };
    auto pass = [&](const int k0, const unsigned s, float4 p, const unsigned long long bl, unsigned& sX, float4& pX, unsigned long long& bX) {
        sX = (unsigned)cN * GS + sub; pX = __ldg(brec + sX); bX = __ldg(exBloom + sX);
        cN = __ldg(candG + min(k0 + 2 * GPP + gq, nc - 1));
        const float hj = p.w; bool in = false; int code = 52;   // (52: no shift)
        if (k0 + gq < nc && hj >= 0.f) {
            if (!inner) {
            // j's image near the group, once (OpenMM's reduction, wrap3's, as integers: the image of j nearest the group's centre)
            float dx = p.x - c.x, dy = p.y - c.y, dz = p.z - c.z;
            const int sz = -(int)rintf(dz * PC.invL[2]); dz += sz * PC.L[2]; dy += sz * PC.cy; dx += sz * PC.cx;
            const int sy = -(int)rintf(dy * PC.invL[1]); dx += sy * PC.bx;
            // (sx -3..3, sy -2..2: with c_y = L_y / 2 - a rhombic dodecahedron's - an atom drifted past its cell since the
            // re-sort is two boxes away in y, three in x; six bits held -2..2 and -1..1, and such a pair took another image.
            // Past these only an atom a half box past its cell: clamped, not written over the slot)
            const int sx = max(-3, min(3, -(int)rintf(dx * PC.invL[0]))), syc = max(-2, min(2, sy)), szc = max(-1, min(1, sz));
            const float3 t = lattice(sx, syc, szc); p.x += t.x; p.y += t.y; p.z += t.z;
            code = (sx + 3) * 15 + (syc + 2) * 3 + (szc + 1);
            }
            // against the group's box (one test)
            const float bx_ = fmaxf(0.f, fabsf(p.x - c.x) - h.x), by_ = fmaxf(0.f, fabsf(p.y - c.y) - h.y), bz_ = fmaxf(0.f, fabsf(p.z - c.z) - h.z);
            in = bx_ * bx_ + by_ * by_ + bz_ * bz_ < r2max;
        }
        const unsigned b = __ballot_sync(0xffffffffu, in);
        if (in) {
            const int at = (head + fill + __popc(b & ((1u << l) - 1))) & 63;   // (a ring: nothing moves when a warp of them is taken)
            cbuf[wl][at] = make_float4(p.x, p.y, p.z, __uint_as_float(__float_as_uint(hj) | ((bl & gbit) ? 0x80000000u : 0u)));   // (the sign: the exception filter's bit)
            cent[wl][at] = (int)(s << 7) | code;
        }
        fill += __popc(b);
        __syncwarp();
        if (fill >= 32) { stage2(32); head += 32; fill -= 32; __syncwarp(); }
    };
    for (int k0 = 0; k0 < nc; k0 += 2 * GPP) {
        pass(k0, sN, pN, bN, sM, pM, bM);
        if (k0 + GPP < nc) pass(k0 + GPP, sM, pM, bM, sN, pN, bN);
    }
    if (fill) stage2(fill);
    if (l == 0) { llen[g] = min(count, PC.lcap);
                  if (count > PC.lcap) { atomicMax(govf + 2 * ngroups + 1, count); if (atomicExch(govf + g, 1) == 0) govf[ngroups + 1 + atomicAdd(govf + ngroups, 1)] = g; } }
    }
}

// Overflow atoms. The list holds every pair within the cutoff while each atom is within its half skin of where it was at
// the build (d_i <= h_i): the pair's reach was rc + h_i + h_j. On a million atoms the fastest few pass their half skin
// every ~3 steps and a whole rebuild followed. Instead the integrator lists the atoms past it (flags[1] of them, from
// flags[2]; past EXCAP it raises the rebuild flag, flags[0]); for one step they are taken out of the pair kernel (the sign
// of their slj.x flipped: their charge and LJ read as zero there) and their pairs computed here directly, a warp an atom,
// from the columns. Every pair without such an atom still meets the list's condition. A step that relists has none.
constexpr int EXCAP = 4096;   // the most overflow atoms a step can hold (the cap in use, chosen by timing, is at most this)
__global__ void flipOverflow(const int* flags, int cap, const int* inv, float2* slj, int* zero = nullptr) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x, count = flags[1];
    if (t == 0 && zero) *zero = 0;   // (overflowForces' atom counter, before it starts)
    if (flags[0] || count > cap || t >= count) return;
    float2* p = slj + inv[flags[2 + t]];
    p->x = __uint_as_float(__float_as_uint(p->x) ^ 0x80000000u);
}
// Direct pairs: an atom's pairs within the cutoff found from the columns, not a list - the overflow atoms' (above) and an
// overflowed group's (a list past its room: the group's atoms against the slots its half of the list would have held).
// MODE 0: overflow atom i (slot si) - every partner but another overflow atom of lower index (that one takes the pair);
// MODE 1: atom of overflowed group g - the partners in later groups, and in g those of lower slot (the half list's rule),
// skipping overflow atoms (theirs). Forces on both atoms; with ENERGY the pairs' energy into e (OpenMM's terms: the
// split's Coulomb, the LB LJ switched, LJPME's share and shift).
struct DirectArgs {
    int ncx, ncy; const unsigned* driftBits; const unsigned* maxHz; const float* sortZ; const int* zbin; const int* colPadStart; const int* colPadEnd;
    const float4* spos; const float2* slj; const int* slotAtom; const int* exStart; const int* exList; const float* sc6;
    const double4* sposD;   // (the double kernels' positions; the search reads spos)
    const unsigned long long* exBloom;   // (a slot's exception partners' groups, mod 64: slotExclusions)
};
template <class R> __device__ __forceinline__ typename V4<R>::t posOf(const DirectArgs& A, int s);
template <> __device__ __forceinline__ float4 posOf<float>(const DirectArgs& A, int s) { return A.spos[s]; }
template <> __device__ __forceinline__ double4 posOf<double>(const DirectArgs& A, int s) { return A.sposD[s]; }
template <bool ENERGY, int MODE, class R = float>
__device__ void directPairs(const DirectArgs& A, int si, int (*rEnd)[32], int (*rS0)[32], int (*rN0)[32], int (*rS1)[32], typename V4<R>::t* force, double& e,
                            const float2* tab = nullptr, const int* scls = nullptr, int ncls = 0) {   // (tab: the Lennard-Jones term by the classes' table - groupForcesT's TAB)
    using V = typename V4<R>::t; const auto& CC = Cst<R>::c(); constexpr int NG = Cst<R>::NG, N6 = Cst<R>::N6;
    const int l = threadIdx.x & 31, wl = threadIdx.x >> 5, ncx = A.ncx, ncy = A.ncy, i = A.slotAtom[si];
    const float colwx = PC.colw[0], colwy = PC.colw[1];
    const float4 c = A.spos[si]; const V cr = posOf<R>(A, si); const R qi = cr.w * CC.k_coul; const float2 li = A.slj[si];
    const R sgi = R(fabsf(li.x)); const R ci6 = A.sc6 ? R(A.sc6[si]) : R(0);   // (sigma's sign is the overflow mark)
    const int e0 = A.exStart[i], e1 = A.exStart[i + 1], g = si / GS, cli = tab ? scls[si] : 0;
    const unsigned long long exb = A.exBloom[si];
    const float slack = __uint_as_float(*A.driftBits), rc = PC.rc;
    const float rfx = (rc + slack) * PC.gfx, rfy = (rc + slack) * PC.gfy;
    const int mx = (int)ceilf(rfx * ncx) + 1, my = (int)ceilf(rfy * ncy) + 1;
    float3 fc = fractional(c.x, c.y, c.z); fc.x -= floorf(fc.x); fc.y -= floorf(fc.y);
    const int ccx = min(ncx - 1, max(0, (int)(fc.x * ncx))), ccy = min(ncy - 1, max(0, (int)(fc.y * ncy)));
    // (each column once: a reach spanning the box takes all of them - a small box's; capping the reach at (n - 1) / 2
    // columns a side left an even count's opposite column unvisited, a 2 nm box's pairs one column apart across it)
    const int sidex = min(2 * mx + 1, ncx), sidey = min(2 * my + 1, ncy), ncand = sidex * sidey;
    const int x0 = 2 * mx + 1 >= ncx ? 0 : ccx - mx, y0 = 2 * my + 1 >= ncy ? 0 : ccy - my;
    const float zreach = rc + __uint_as_float(*A.maxHz) + slack;
    R fx = 0, fy = 0, fz = 0;
    for (int c0 = 0; c0 < ncand; c0 += 32) {
        const int ci = c0 + l;
        int q0 = 0, q1 = 0, r0 = 0, r1 = 0;
        if (ci < ncand) {
            const int qx = (int)((ci + 0.5f) / sidey);   // (ci / sidey, exact for these few)
            int cx = x0 + qx, cy = y0 + ci - qx * sidey;
            cx += cx < 0 ? ncx : (cx >= ncx ? -ncx : 0); cy += cy < 0 ? ncy : (cy >= ncy ? -ncy : 0);
            bool near;
            if (!PC.tric) {
                const float dx = fmaxf(0.f, fabsf(wrap((cx + 0.5f) * colwx - c.x, 0)) - 0.5f * colwx - slack),
                            dy = fmaxf(0.f, fabsf(wrap((cy + 0.5f) * colwy - c.y, 1)) - 0.5f * colwy - slack);
                near = dx * dx + dy * dy < PC.rc2;
            } else {
                const float ux = (cx + 0.5f) / ncx - fc.x, uy = (cy + 0.5f) / ncy - fc.y;
                near = fabsf(ux - rintf(ux)) - 0.5f / ncx < rfx && fabsf(uy - rintf(uy)) - 0.5f / ncy < rfy;
            }
            if (near) {
                const int col = cx * ncy + cy, g0 = A.colPadStart[col] / GS, g1 = A.colPadEnd[col] / GS;
                auto lower = [&](float z) {
                    int bb = min(NZB - 1, max(0, (int)(z * PC.invL[2] * NZB))), a = A.zbin[col * NZB + bb];
                    while (a < g1 && A.sortZ[a] < z) a++;
                    return a;
                };
                const float lo = c.z - zreach, hi = c.z + zreach;
                if (hi - lo >= PC.L[2]) { q0 = g0; q1 = g1; }
                else {
                    const float a_ = lo - PC.L[2] * floorf(lo * PC.invL[2]), b_ = hi - PC.L[2] * floorf(hi * PC.invL[2]);
                    if (a_ <= b_) { q0 = lower(a_); q1 = lower(b_); }
                    else { q0 = g0; q1 = lower(b_); r0 = lower(a_); r1 = g1; }
                }
            }
        }
        // the warp's runs packed end to end (as the list search does), a lane a candidate slot
        const int n0 = q1 - q0, n1 = r1 - r0;
        int inc = (n0 + n1) * GS;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, inc, o); if (l >= o) inc += v; }
        const int all = __shfl_sync(0xffffffffu, inc, 31);
        __syncwarp();
        rEnd[wl][l] = inc; rS0[wl][l] = q0 * GS; rN0[wl][l] = n0 * GS; rS1[wl][l] = r0 * GS;
        __syncwarp();
        // a pass's slots are asked for a pass early (atom, LJ, position: three loads at once, where each waited for the
        // one before behind a branch), into the registers the pass in hand is not reading - as the list build's
        auto look = [&](const int base, int& sl, bool& has, int& j, float2& lj, V& pj) {
            const int it = base + l; has = it < all; sl = 0;
            if (has) {
                int o = 0;
#pragma unroll
                for (int step = 16; step; step >>= 1) if (rEnd[wl][o + step - 1] <= it) o += step;
                const int off = it - (o ? rEnd[wl][o - 1] : 0), k0 = rN0[wl][o];
                sl = off < k0 ? rS0[wl][o] + off : rS1[wl][o] + off - k0;
            }
            j = A.slotAtom[sl]; lj = A.slj[sl]; pj = posOf<R>(A, sl);
        };
        auto eval = [&](const int sl, const bool has, const int j, const float2 lj, const V pj) {
            if (!has || j < 0 || j == i) return;
            if (MODE == 1 && !(sl / GS > g || (sl / GS == g && sl < si))) return;   // (the half list's own)
            if (__float_as_uint(lj.x) >> 31) { if (MODE == 1 || j < i) return; }   // (an overflow atom's: its own)
            R dx = cr.x - pj.x, dy = cr.y - pj.y, dz = cr.z - pj.z; wrap3T<R>(dx, dy, dz);
            const R r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= CC.rc2) return;
            if ((exb >> ((sl / GS) & 63)) & 1ull) {   // (a partner's group, perhaps: the partners walked)
                bool ex = false;
                for (int q = e0; q < e1; q++) ex |= A.exList[q] == j;
                if (ex) return;
            }
            const R ir = rsq<R>(r2), ir2 = ir * ir, u = r2 * CC.inv_rc2, qq = qi * pj.w;
            R fr = qq * (ir * ir2 + hornerT<NG - 1>(CC.dpgs, u));
            if (ENERGY) e += (double)(qq * (ir - hornerT<NG>(CC.pg, u) * CC.inv_rc));
            if (tab) {
                const int clj = scls[sl];
                if (cli && clj) {
                    const float2 ab = tab[cli * ncls + clj]; const R ir6 = ir2 * ir2 * ir2;
                    R elj = (R(ab.x) * ir6 - R(ab.y)) * ir6, frlj = (R(12) * R(ab.x) * ir6 - R(6) * R(ab.y)) * ir6 * ir2; ljSwitchT<R>(r2, ir, elj, frlj); fr += frlj;
                    if (ENERGY) e += (double)elj;
                }
            }
            const R ep24 = tab ? R(0) : R(li.y) * R(lj.y);
            if (ep24 != R(0)) {
                const R sg = sgi + R(fabsf(lj.x)), sr2 = sg * sg * ir2, sr6 = sr2 * sr2 * sr2;
                R elj = (R(1) / R(6)) * ep24 * (sr6 * sr6 - sr6), frlj = ep24 * sr6 * (R(2) * sr6 - R(1)) * ir2; ljSwitchT<R>(r2, ir, elj, frlj); fr += frlj;
                if (ENERGY) e += (double)elj;
                if (A.sc6) {   // (LJPME's share of the pair, and its shift)
                    const R c6 = ci6 * R(A.sc6[sl]); fr += c6 * hornerT<N6 - 1>(CC.dp6s, u);
                    if (ENERGY) { const R sc2 = sg * sg * CC.inv_rc2, s6 = sc2 * sc2 * sc2; e += (double)(c6 * (hornerT<N6>(CC.p6, u) - CC.inv_rc6) - (R(1) / R(6)) * ep24 * (s6 * s6 - s6)); }
                }
            }
            fx += fr * dx; fy += fr * dy; fz += fr * dz;
            atomicAdd(&force[sl].x, -fr * dx); atomicAdd(&force[sl].y, -fr * dy); atomicAdd(&force[sl].z, -fr * dz);
        };
        int sA = 0, sB = 0, jA = -1, jB = -1; bool hA = false, hB = false; float2 lA = make_float2(0.f, 0.f), lB = lA; V pA = cr, pB = cr;
        if (all > 0) look(0, sA, hA, jA, lA, pA);
        for (int base = 0; base < all; base += 64) {
            look(base + 32, sB, hB, jB, lB, pB); eval(sA, hA, jA, lA, pA);
            if (base + 32 < all) { look(base + 64, sA, hA, jA, lA, pA); eval(sB, hB, jB, lB, pB); }
        }
        __syncwarp();
    }
    for (int o = 16; o; o >>= 1) { fx += __shfl_xor_sync(0xffffffffu, fx, o); fy += __shfl_xor_sync(0xffffffffu, fy, o); fz += __shfl_xor_sync(0xffffffffu, fz, o); }
    if (l == 0) { atomicAdd(&force[si].x, fx); atomicAdd(&force[si].y, fy); atomicAdd(&force[si].z, fz); }
}
template <class R = float>
__global__ void __launch_bounds__(128) overflowForces(const int* flags, int cap, DirectArgs A, const int* inv, typename V4<R>::t* force, const int* skip, int* work,
                                                      const float2* tab = nullptr, const int* scls = nullptr, int ncls = 0) {
    if (skip && *skip) return;   // (the pairs are the all-pairs fallback's this evaluation: allpairs.cuh)
    const int count = flags[1];
    __shared__ int rEnd[4][32], rS0[4][32], rN0[4][32], rS1[4][32];
    if (flags[0] || count > cap) return;
    // a warp takes the next atom from the counter, on a grid of a few blocks an SM: every block is resident at once, so
    // the pair kernel, submitted after this one, runs beside it (a warp an atom on a grid of cap warps did not fit at
    // once past ~2,000 atoms, and the pair kernel waited behind its blocks)
    double e = 0;
    for (;;) {
        int w = 0; if ((threadIdx.x & 31) == 0) w = atomicAdd(work, 1); w = __shfl_sync(0xffffffffu, w, 0);
        if (w >= count) break;
        directPairs<false, 0, R>(A, inv[flags[2 + w]], rEnd, rS0, rN0, rS1, force, e, tab, scls, ncls);
        __syncwarp();
    }
}

// exception partners in slot numbers (per rebuild), and each slot's lowest and highest partner slot: a list build skips
// the partner loop for a group no partner is in (it was a third of the build's stalls, in dependent loads)
// ...and each slot's partners as (group, mask) pairs - the group, and which of its 8 atoms are partners - at most EXG
// of them: a list build asks "is j excluded with any of group g's atoms" with one look at j's few pairs instead of a
// walk over its partners (the walk was 17% of the build's instructions, in dependent loads, on ApoA1's lipids)

// (exBloom: bit (group % 64) set for each partner's group - one load says "certainly no partner in this group" for
// nearly every candidate, where the slot range of the partners, wide for a lipid or a protein atom, let most through)
__global__ void slotExclusions(int n, const int* exStart, const int* exList, const int* inv, int* exSlot,
                               int2* exGroup, unsigned long long* exBloom, int* overflow, const int* when = nullptr) {
    if (when && !*when) return;
    int o = blockIdx.x * blockDim.x + threadIdx.x; if (o >= n) return;
    int ng = 0;
    int2 grp[EXG];
    for (int k = exStart[o]; k < exStart[o + 1]; k++) {
        int ps = inv[exList[k]]; exSlot[k] = ps;
        int gq = ps / GS, bit = 1 << (ps % GS), t = 0;
        if (ng > EXG) continue;   // (past the table: the partners' slots are all that is wanted, exSlot above)
        for (; t < ng; t++) if (grp[t].x == gq) { grp[t].y |= bit; break; }
        if (t == ng) { if (ng == EXG) { ng = EXG + 1; continue; } grp[ng++] = make_int2(gq, bit); }
    }
    const int s = inv[o];
    if (ng > EXG) {   // partners in more groups than the table holds (a sparse layout: a molecule in vacuum, spread): the
                      // slot marked (-2) for the list build to walk its partners itself, and every group "might"
        exBloom[s] = ~0ull; exGroup[(size_t)s * EXG] = make_int2(-2, 0);   // (the mark is all that is read)
        return;
    }
    unsigned long long bloom = 0;
    for (int t = 0; t < ng; t++) bloom |= 1ull << (grp[t].x & 63);
    exBloom[s] = bloom;
    // the table as far as it is read: its pairs, then the end mark through the pair of entries the reader takes together
    // (the whole table, 128 bytes a slot, was 52 MB written at every re-sort on Cellulose: 318 us)
    for (int t = 0, e = min(EXG, (ng & ~1) + 2); t < e; t++) exGroup[(size_t)s * EXG + t] = t < ng ? grp[t] : make_int2(-1, 0);
}

// The half list, transposed: lane l takes list entry l of each 32 and walks the group's 8 i atoms (read from shared
// memory, the same address in every lane: a broadcast). j's force stays in the lane; the 8 i forces accumulate in each
// lane and are summed across the warp once at the end (24 values), instead of a reduction every step.
// FB: a non-periodic system's (CutoffNonPeriodic), whose evaluation may find its atoms spread past the internal box the
// list works in (*skip set): the kernel's blocks then take every pair within the cutoff, tile by tile (allpairs.cuh),
// instead of the list - one launch either way
// LJP: OpenMM's LJPME - each pair inside the cutoff adds the dispersion mesh's share back, C6 g(beta r)/r^6 (C6 = c_i c_j,
// sc6: each slot's c), and its energy is shifted as OpenMM's (by its LB LJ and C6 / rc^6 at the cutoff; the switch, if
// any, on the LB LJ alone: measured)
// TAB: the Lennard-Jones term from a table by the two atoms' classes (tab: A, B of A / r^12 - B / r^6, ncls a side;
// scls: each slot's class, 0 an atom with none) in place of the Lorentz-Berthelot one - a caller's own pair term of
// that form (CHARMM's NBFIX as a CustomNonbondedForce) with this one's, in this one pass over the list
template <bool ENERGY, bool FB = false, bool LJP = false, class R = float, bool TAB = false>
// (the hot variant - float, forces only - held to 64 registers, 8 blocks an SM: occupancy 44 -> 50%, Cellulose 1329 ->
// 1312 us a step, DHFR unchanged, no spills; the double, energy, LJPME and fallback variants spill under it, 12-1160 bytes)
__global__ void __launch_bounds__(128, (std::is_same<R, float>::value && !ENERGY && !FB && !LJP) ? 8 : 1) groupForcesT(int ngroups, int nchunk, int chunk, const int* list, const Mask* lexcl, const int* llen,
                                                    const typename V4<R>::t* spos, const float2* slj, const int* slotAtom,
                                                    typename V4<R>::t* force, double* energy, const int* skip, AllPairArgs ap = AllPairArgs{}, const float* sc6 = nullptr,
                                                    const int* govf = nullptr, const DirectArgs* da = nullptr, const float2* tab = nullptr, const int* scls = nullptr, int ncls = 0) {
    // (R: the arithmetic's precision - the positions, forces and constants; the list, its images and the overflow marks
    // are float's whichever)
    using V = typename V4<R>::t; const auto& C = Cst<R>::c(); constexpr int NG = Cst<R>::NG, N6 = Cst<R>::N6;
    if constexpr (FB) {
        if (*skip) {
            __shared__ V apP[4][32]; __shared__ float2 apL[4][32];
            const int wl = threadIdx.x >> 5; double e = 0;
            allPairBody<ENERGY, true, R, false>(ap, blockIdx.x * 4 + wl, (long long)gridDim.x * 4, apP[wl], apL[wl], force, e);
            if (ENERGY) { for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o); if ((threadIdx.x & 31) == 0) atomicAdd(energy, e); }
            return;
        }
    }
    __shared__ V shift[105];
    __shared__ V ip[4][GS]; __shared__ float2 il[4][GS]; __shared__ float ic6[4][GS]; __shared__ int icl[4][GS];
    const int wl = threadIdx.x >> 5, l = threadIdx.x & 31;
    for (int k = threadIdx.x; k < 105; k += blockDim.x) {   // (an entry's image: sx a + sy b + sz c)
        R tx, ty, tz; latticeT<R>(R(k / 15 - 3), R(k / 3 % 5 - 2), R(k % 3 - 1), tx, ty, tz);
        shift[k] = V4<R>::make(tx, ty, tz, R(0));
    }
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, g = w / nchunk, c0 = (w % nchunk) * chunk;
    // the loads a block starts with, issued together: the list's length, its first entries and their j atoms beside the
    // group's own atoms (one after another - the atoms, the block's barrier, the overflow mark, the length, the entries,
    // their atoms - they were five waits before a block's first pair, ~70 us of Cellulose's 690)
    const int* L_ = list + (size_t)g * PC.lcap; const Mask* E_ = lexcl + (size_t)g * PC.lcap;
    int k = c0 + l, len = 0, ent = 0, gov = 0; unsigned exn = 0u;
    if (g < ngroups) { len = min(llen[g], c0 + chunk); gov = govf ? govf[g] : 0; if (k < PC.lcap) { ent = __ldg(L_ + k); exn = __ldg(E_ + k); } }
    if (k >= len || gov) { ent = 0; exn = 0u; }
    V pjn = ldgV(spos + (ent >> 7)); float2 ljn = __ldg(slj + (ent >> 7)); float cjn = LJP ? __ldg(sc6 + (ent >> 7)) : 0.f; int cln = TAB ? __ldg(scls + (ent >> 7)) : 0;
    if (g < ngroups && l < GS) {
        V p = spos[g * GS + l]; p.w *= C.k_coul; float2 q = slj[g * GS + l];
        if (__float_as_uint(q.x) >> 31) { p.w = R(0); q.y = 0.f; }      // an overflow atom: its pairs are overflowForces'
        ip[wl][l] = p; il[wl][l] = q;
        if (LJP) ic6[wl][l] = sc6[g * GS + l];
        if (TAB) icl[wl][l] = (__float_as_uint(q.x) >> 31) ? 0 : scls[g * GS + l];   // (an overflow atom: none here)
    }
    __syncthreads();
    if (g >= ngroups) return;
    if (gov) {   // (its list past its room: its atoms' pairs from the columns instead - the half the list held - by
                             // the group's first warp, OpenMM's terms the same; the host grows the list at a check)
        __shared__ int rE[4][32], rS0[4][32], rN0[4][32], rS1[4][32];
        if (c0 == 0) {
            double ed = 0;
            for (int a = 0; a < GS; a++) {
                const int si = g * GS + a;
                if (slotAtom[si] < 0 || (__float_as_uint(slj[si].x) >> 31)) continue;   // (an overflow atom: overflowForces')
                directPairs<ENERGY, 1, R>(*da, si, rE, rS0, rN0, rS1, force, ed, TAB ? tab : nullptr, scls, ncls);
            }
            if (ENERGY) { for (int o = 16; o; o >>= 1) ed += __shfl_xor_sync(0xffffffffu, ed, o); if (l == 0) atomicAdd(energy, ed); }
        }
        return;
    }
    if (c0 >= len) return;
    R fi[GS][3];
#pragma unroll
    for (int a = 0; a < GS; a++) fi[a][0] = fi[a][1] = fi[a][2] = R(0);
    R e = 0;
    // the next entry's j is loaded before this one is computed (the kernel waited on these gathers: long-scoreboard
    // stalls first, with a third of the warps resident on DHFR)
    for (; k < len; k += 32) {
        const int sj = ent >> 7; const V sh = shift[ent & 127];
        V pj = pjn; float2 lj = ljn; float cj = cjn; const unsigned ex = exn; int cl = cln;
        if (k + 32 < len) { ent = __ldg(L_ + k + 32); exn = __ldg(E_ + k + 32); pjn = ldgV(spos + (ent >> 7)); ljn = __ldg(slj + (ent >> 7)); if (LJP) cjn = __ldg(sc6 + (ent >> 7)); if (TAB) cln = __ldg(scls + (ent >> 7)); }
        pj.x += sh.x; pj.y += sh.y; pj.z += sh.z;          // j's image near the group
        if (__float_as_uint(lj.x) >> 31) { pj.w = R(0); lj.y = 0.f; cj = 0.f; cl = 0; }   // an overflow atom: its pairs are overflowForces'
        R gx = 0, gy = 0, gz = 0;
#pragma unroll
        for (int a = 0; a < GS; a++) {
            // branch-free: every lane computes all 8 (the expensive path ran whenever any lane needed it - nearly always -
            // and the branch kept the compiler from interleaving the 8 independent computations); an out-of-range or
            // excluded pair is a zero factor. The branch left is uniform: does the group's atom have LJ at all
            const V pi = ip[wl][a];
            const R dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
            const R r2 = dx * dx + dy * dy + dz * dz;
            const bool on = ((ex >> a) & 1u) && r2 < C.rc2;
            const R rs = on ? r2 : C.rc2;                       // a safe argument where off
            const R ir = rsq<R>(rs), ir2 = ir * ir, u = rs * C.inv_rc2;
            const R qq = on ? pi.w * pj.w : R(0);
            R fr = qq * (ir * ir2 + hornerT<NG - 1>(C.dpgs, u));     // dpgs: dPg/du with 2/rc^3 folded in
            if (ENERGY) e += qq * (ir - hornerT<NG>(C.pg, u) * C.inv_rc);
            if constexpr (TAB) {
                const int ci = icl[wl][a];
                if (ci != 0) {                                 // uniform: the group's atom has a class (not a water hydrogen)
                    const float2 ab = __ldg(tab + ci * ncls + cl);
                    const R ir6 = ir2 * ir2 * ir2, A_ = on ? R(ab.x) : R(0), B_ = on ? R(ab.y) : R(0);
                    R elj = (A_ * ir6 - B_) * ir6, frlj = (R(12) * A_ * ir6 - R(6) * B_) * ir6 * ir2;
                    ljSwitchT<R>(rs, ir, elj, frlj);
                    if (ENERGY) e += elj;
                    fr += frlj;
                }
            } else {
            const float2 li = il[wl][a];
            if (li.y != 0.f) {                                 // uniform: the group's atom has LJ (not a water hydrogen)
                const R ep24 = on ? R(li.y) * R(lj.y) : R(0);  // 24 eps (each atom holds sqrt(24 eps))
                const R sg = R(li.x) + R(lj.x), sr2 = sg * sg * ir2, sr6 = sr2 * sr2 * sr2;
                R elj = (R(1) / R(6)) * ep24 * (sr6 * sr6 - sr6), frlj = ep24 * sr6 * (R(2) * sr6 - R(1)) * ir2;
                ljSwitchT<R>(rs, ir, elj, frlj);
                if (ENERGY) e += elj;
                fr += frlj;
                if (LJP) {
                    const R c6 = on ? R(ic6[wl][a]) * R(cj) : R(0);
                    fr += c6 * hornerT<N6 - 1>(C.dp6s, u);
                    if (ENERGY) { const R sc2 = sg * sg * C.inv_rc2, s6 = sc2 * sc2 * sc2; e += c6 * (hornerT<N6>(C.p6, u) - C.inv_rc6) - (R(1) / R(6)) * ep24 * (s6 * s6 - s6); }
                }
            }
            }
            fi[a][0] += fr * dx; fi[a][1] += fr * dy; fi[a][2] += fr * dz;
            gx += fr * dx; gy += fr * dy; gz += fr * dz;
        }
        if (gx != R(0) || gy != R(0) || gz != R(0)) { atomicAdd(&force[sj].x, -gx); atomicAdd(&force[sj].y, -gy); atomicAdd(&force[sj].z, -gz); }
    }
#pragma unroll
    for (int a = 0; a < GS; a++)
#pragma unroll
        for (int c = 0; c < 3; c++) {
            R v = fi[a][c];
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            fi[a][c] = v;
        }
    if (l < GS) {
        R vx = 0, vy = 0, vz = 0;
#pragma unroll
        for (int a = 0; a < GS; a++) if (a == l) { vx = fi[a][0]; vy = fi[a][1]; vz = fi[a][2]; }
        atomicAdd(&force[g * GS + l].x, vx); atomicAdd(&force[g * GS + l].y, vy); atomicAdd(&force[g * GS + l].z, vz);
    }
    if (ENERGY) {
        double ed = e;
        for (int o = 16; o; o >>= 1) ed += __shfl_xor_sync(0xffffffffu, ed, o);
        if (l == 0) atomicAdd(energy, ed);
    }
}

}  // namespace omm
