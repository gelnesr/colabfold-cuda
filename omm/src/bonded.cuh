// The bonded forces in OpenMM's forms: HarmonicBondForce E = k/2 (r - r0)^2, HarmonicAngleForce E = k/2 (theta - theta0)^2,
// PeriodicTorsionForce E = k (1 + cos(n phi - phase)). A thread a term, system order, minimum image on every vector,
// forces added atomically. Held to OpenMM's own bonded forces (omm-md --check).
#pragma once
#include "shortrange.cuh"   // PC (the box), wrap
#include <functional>
#include <vector>

namespace omm {

struct BondTerm { int i, j; float r0, k; };
struct AngleTerm { int i, j, k; float t0, kk; };
struct TorsionTerm { int i, j, k, l, n; float phase, kk; };

__device__ __forceinline__ float3 dvec(const float4* x, int a, int b) {     // x_a - x_b, minimum image
    float4 p = x[a], q = x[b];
    // (a triclinic box's image: a term across its c face moves in x and y too)
    float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z; wrap3(dx, dy, dz);
    return make_float3(dx, dy, dz);
}
__device__ __forceinline__ void addf(float4* f, int a, float x, float y, float z) {
    atomicAdd(&f[a].x, x); atomicAdd(&f[a].y, y); atomicAdd(&f[a].z, z);
}
__device__ __forceinline__ float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 cross3(float3 a, float3 b) { return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }

template <bool ENERGY>
__global__ void bondedForces(int nb, const BondTerm* bonds, int na, const AngleTerm* angles, int nt, const TorsionTerm* tors,
                             const float4* x, float4* f, double* energy) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    float e = 0.f;
    if (t < nb) {
        BondTerm b = bonds[t];
        float3 d = dvec(x, b.i, b.j); float r = sqrtf(dot3(d, d)), dr = r - b.r0;
        if (ENERGY) e = 0.5f * b.k * dr * dr;
        float s = -b.k * dr / r;
        addf(f, b.i, s * d.x, s * d.y, s * d.z); addf(f, b.j, -s * d.x, -s * d.y, -s * d.z);
    } else if (t < nb + na) {
        AngleTerm a = angles[t - nb];
        float3 v1 = dvec(x, a.i, a.j), v2 = dvec(x, a.k, a.j);
        float l1 = sqrtf(dot3(v1, v1)), l2 = sqrtf(dot3(v2, v2));
        float c = fminf(1.f, fmaxf(-1.f, dot3(v1, v2) / (l1 * l2)));
        float th = acosf(c), s = sqrtf(fmaxf(1e-12f, 1.f - c * c)), dE = a.kk * (th - a.t0);
        if (ENERGY) e = 0.5f * a.kk * (th - a.t0) * (th - a.t0);
        // F_i = dE/(l1 sin) (v2/l2 - c v1/l1), F_k = dE/(l2 sin) (v1/l1 - c v2/l2), F_j = -(F_i + F_k)
        float gi = dE / (l1 * s), gk = dE / (l2 * s);
        float3 fi = make_float3(gi * (v2.x / l2 - c * v1.x / l1), gi * (v2.y / l2 - c * v1.y / l1), gi * (v2.z / l2 - c * v1.z / l1));
        float3 fk = make_float3(gk * (v1.x / l1 - c * v2.x / l2), gk * (v1.y / l1 - c * v2.y / l2), gk * (v1.z / l1 - c * v2.z / l2));
        addf(f, a.i, fi.x, fi.y, fi.z); addf(f, a.k, fk.x, fk.y, fk.z); addf(f, a.j, -fi.x - fk.x, -fi.y - fk.y, -fi.z - fk.z);
    } else if (t < nb + na + nt) {
        TorsionTerm q = tors[t - nb - na];
        // GROMACS's form (do_dih_fup): r_ij = x_i - x_j, r_kj = x_k - x_j, r_kl = x_k - x_l, m = r_ij x r_kj, n = r_kj x r_kl
        float3 rij = dvec(x, q.i, q.j), rkj = dvec(x, q.k, q.j), rkl = dvec(x, q.k, q.l);
        float3 m = cross3(rij, rkj), nn = cross3(rkj, rkl);
        float lkj2 = dot3(rkj, rkj), lkj = sqrtf(lkj2);
        float phi = atan2f(lkj * dot3(rij, nn), dot3(m, nn));
        float arg = q.n * phi - q.phase;
        if (ENERGY) e = q.kk * (1.f + cosf(arg));
        float dE = -q.kk * q.n * sinf(arg);                     // dE/dphi
        float im = dE * lkj / dot3(m, m), in_ = dE * lkj / dot3(nn, nn);
        float3 fi = make_float3(-im * m.x, -im * m.y, -im * m.z), fl = make_float3(in_ * nn.x, in_ * nn.y, in_ * nn.z);
        float p = dot3(rij, rkj) / lkj2, r = dot3(rkl, rkj) / lkj2;
        float3 sv = make_float3(p * fi.x - r * fl.x, p * fi.y - r * fl.y, p * fi.z - r * fl.z);
        float3 fj = make_float3(-(fi.x - sv.x), -(fi.y - sv.y), -(fi.z - sv.z));
        float3 fk = make_float3(-(fl.x + sv.x), -(fl.y + sv.y), -(fl.z + sv.z));
        addf(f, q.i, fi.x, fi.y, fi.z); addf(f, q.j, fj.x, fj.y, fj.z); addf(f, q.k, fk.x, fk.y, fk.z); addf(f, q.l, fl.x, fl.y, fl.z);
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(energy, (double)e);
    }
}

// The bonded terms and the exceptions without atomics, in two passes. termForces: a thread a term (bonds, then angles,
// torsions, exceptions - contiguous ranges, so a warp rarely mixes kinds) writes the force on each of its atoms into a
// slot of its own. sumSlots: a thread an atom adds its slots and stores the atom's force. (A thread a term adding into its atoms was ~1.8M float atomics a
// step on ApoA1: bonded 57 us and exceptions 41. A thread an atom computing every term it is in was 180 us on DHFR:
// a few protein atoms carry ~100 terms and their warps ran long after the rest.) Exceptions here are the nonbonded
// force's: their own Coulomb and LJ at full range, minus the mesh's share qi qj g(s)/r (PC holds the split).
struct ExceptionTerm { int i, j; float qq, sig, eps; };
struct TermBases { int nb, na, nt, nx; };   // counts of each kind

constexpr int SCH = 256;
// a warp's chunk of SCH slots from b0, summed into f (sumSlotsChunk's body; a slot's w: its atom, written with it)
__device__ __forceinline__ void sumChunk(int b0, int nslots, const float4* slot, float4* f) {
    const int l = threadIdx.x & 31;
    float4 g[SCH / 32]; int o[SCH / 32];
#pragma unroll
    for (int it = 0; it < SCH / 32; it++) {
        int k = b0 + it * 32 + l; bool in = k < nslots;
        g[it] = in ? __ldg(slot + k) : make_float4(0.f, 0.f, 0.f, 0.f); o[it] = in ? __float_as_int(g[it].w) : -1 - l;
    }
#pragma unroll
    for (int it = 0; it < SCH / 32; it++) {
        float x = g[it].x, y = g[it].y, z = g[it].z; const int ow = o[it];
        // the run's first lane: an atom can come back after others within 32 slots (its slots of the next kind), and
        // the scan must not add an earlier run of it across them
        const int before = __shfl_up_sync(0xffffffffu, ow, 1);
        const unsigned heads = __ballot_sync(0xffffffffu, l == 0 || ow != before);
        const int start = 31 - __clz(heads & (0xffffffffu >> (31 - l)));
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float xs = __shfl_up_sync(0xffffffffu, x, d), ys = __shfl_up_sync(0xffffffffu, y, d), zs = __shfl_up_sync(0xffffffffu, z, d);
            if (l - d >= start) { x += xs; y += ys; z += zs; }
        }
        int on = __shfl_down_sync(0xffffffffu, ow, 1);
        if (ow >= 0 && (l == 31 || on != ow)) { atomicAdd(&f[ow].x, x); atomicAdd(&f[ow].y, y); atomicAdd(&f[ow].z, z); }
    }
}
template <bool ENERGY>
// tslot: each term's slots, one an atom of it (2 ints a bond, 3 an angle, 4 a torsion, 2 an exception, each kind after
// the last) - numbered kind by kind and, within a kind, atom by atom: an atom's slots of a kind are contiguous, so the
// sum streams them, and a kind's terms write its own stretch of the slots densely (numbered by term, the sum gathered
// from all over memory: 76 us on ApoA1; numbered atom by atom across the kinds, each kind's terms wrote a strided part
// of every atom's stretch: termForces 120 -> 107 us on Cellulose). A slot stays a float4: 12-byte slots, unaligned
// stores, were 137-173 us.
__global__ void termForces(TermBases T, const BondTerm* bonds, const AngleTerm* angles, const TorsionTerm* tors,
                           const ExceptionTerm* exc, const int* tslot, const float4* x, float4* slot, double* energy, int* work = nullptr) {
    // work: the grid is a few blocks an SM, each taking the next 256 terms from the counter until none are left - blocks
    // that are all resident at once, so a kernel submitted after this one (the pair kernel) runs beside it and not behind
    // (a step's kernels otherwise run one after another: a kernel's blocks are handed out after those of the one
    // submitted before it). Cellulose 1221 -> 1205 us a step and STMV 2948 -> 2910 with a block an SM (two: 1209, four:
    // 1227); DHFR and ApoA1, whose plain grids are a few blocks an SM, lose 0.5% to it and keep the plain grid. The sum
    // fused in behind a count of blocks done, so that it too ran beside the pair kernel, gained nothing.
    float e = 0.f;
    __shared__ int nextBase;
    const int total = T.nb + T.na + T.nt + T.nx;
    for (bool once = true;; once = false) {
    int t;
    if (work) { if (threadIdx.x == 0) nextBase = atomicAdd(work, (int)blockDim.x); __syncthreads(); t = nextBase + threadIdx.x; const bool done = nextBase >= total; __syncthreads(); if (done) break; }
    else { if (!once) break; t = blockIdx.x * blockDim.x + threadIdx.x; }
    if (t < T.nb) {
        BondTerm b = bonds[t];
        float3 d = dvec(x, b.i, b.j); float r = sqrtf(dot3(d, d)), dr = r - b.r0;
        if (ENERGY) e = 0.5f * b.k * dr * dr;
        float s = -b.k * dr / r;
        const int o0 = tslot[2 * t], o1 = tslot[2 * t + 1];   // (loaded before the stores: the compiler cannot tell the two arrays apart)
        slot[o0] = make_float4(s * d.x, s * d.y, s * d.z, __int_as_float(b.i)); slot[o1] = make_float4(-s * d.x, -s * d.y, -s * d.z, __int_as_float(b.j));
    } else if ((t -= T.nb) < T.na) {
        AngleTerm a = angles[t];
        float3 v1 = dvec(x, a.i, a.j), v2 = dvec(x, a.k, a.j);
        float l1 = sqrtf(dot3(v1, v1)), l2 = sqrtf(dot3(v2, v2));
        float c = fminf(1.f, fmaxf(-1.f, dot3(v1, v2) / (l1 * l2)));
        float th = acosf(c), sn = sqrtf(fmaxf(1e-12f, 1.f - c * c)), dE = a.kk * (th - a.t0);
        if (ENERGY) e = 0.5f * a.kk * (th - a.t0) * (th - a.t0);
        float gi = dE / (l1 * sn), gk = dE / (l2 * sn);
        float3 fi = make_float3(gi * (v2.x / l2 - c * v1.x / l1), gi * (v2.y / l2 - c * v1.y / l1), gi * (v2.z / l2 - c * v1.z / l1));
        float3 fk = make_float3(gk * (v1.x / l1 - c * v2.x / l2), gk * (v1.y / l1 - c * v2.y / l2), gk * (v1.z / l1 - c * v2.z / l2));
        const int* o = tslot + 2 * T.nb + 3 * t; const int o0 = o[0], o1 = o[1], o2 = o[2];
        slot[o0] = make_float4(fi.x, fi.y, fi.z, __int_as_float(a.i)); slot[o1] = make_float4(-fi.x - fk.x, -fi.y - fk.y, -fi.z - fk.z, __int_as_float(a.j)); slot[o2] = make_float4(fk.x, fk.y, fk.z, __int_as_float(a.k));
    } else if ((t -= T.na) < T.nt) {
        TorsionTerm q = tors[t];
        float3 rij = dvec(x, q.i, q.j), rkj = dvec(x, q.k, q.j), rkl = dvec(x, q.k, q.l);
        float3 m = cross3(rij, rkj), nn = cross3(rkj, rkl);
        float lkj2 = dot3(rkj, rkj), lkj = sqrtf(lkj2);
        float phi = atan2f(lkj * dot3(rij, nn), dot3(m, nn));
        float arg = q.n * phi - q.phase;
        if (ENERGY) e = q.kk * (1.f + cosf(arg));
        float dE = -q.kk * q.n * sinf(arg);
        float im = dE * lkj / dot3(m, m), in_ = dE * lkj / dot3(nn, nn);
        float3 fi = make_float3(-im * m.x, -im * m.y, -im * m.z), fl = make_float3(in_ * nn.x, in_ * nn.y, in_ * nn.z);
        float p = dot3(rij, rkj) / lkj2, rr = dot3(rkl, rkj) / lkj2;
        float3 sv = make_float3(p * fi.x - rr * fl.x, p * fi.y - rr * fl.y, p * fi.z - rr * fl.z);
        const int* o = tslot + 2 * T.nb + 3 * T.na + 4 * t; const int o0 = o[0], o1 = o[1], o2 = o[2], o3 = o[3];
        slot[o0] = make_float4(fi.x, fi.y, fi.z, __int_as_float(q.i));
        slot[o1] = make_float4(-(fi.x - sv.x), -(fi.y - sv.y), -(fi.z - sv.z), __int_as_float(q.j));
        slot[o2] = make_float4(-(fl.x + sv.x), -(fl.y + sv.y), -(fl.z + sv.z), __int_as_float(q.k));
        slot[o3] = make_float4(fl.x, fl.y, fl.z, __int_as_float(q.l));
    } else if ((t -= T.nt) < T.nx) {
        ExceptionTerm q = exc[t];
        float3 d = dvec(x, q.i, q.j);
        float r2 = dot3(d, d), ir = rsqrtf(r2), ir2 = ir * ir;
        float qm = PC.k_coul * x[q.i].w * x[q.j].w, qe = PC.k_coul * q.qq;
        float fr = qe * ir * ir2, ee = qe * ir;
        if (r2 < PC.rc2) {
            float u = r2 * PC.inv_rc * PC.inv_rc;
            float pg = horner<NPG>(PC.pg, u), dpg = horner<NPG - 1>(PC.dpg, u);
            ee -= qm * pg * PC.inv_rc; fr += qm * dpg * PC.two_inv_rc3;
        } else { ee -= qm * ir; fr -= qm * ir * ir2; }
        if (q.eps != 0.f) {
            float sr2 = q.sig * q.sig * ir2, sr6 = sr2 * sr2 * sr2;
            ee += 4.f * q.eps * (sr6 * sr6 - sr6); fr += 24.f * q.eps * (2.f * sr6 * sr6 - sr6) * ir2;
        }
        if (ENERGY) e = ee;
        const int* o = tslot + 2 * T.nb + 3 * T.na + 4 * T.nt + 2 * t; const int o0 = o[0], o1 = o[1];
        slot[o0] = make_float4(fr * d.x, fr * d.y, fr * d.z, __int_as_float(q.i)); slot[o1] = make_float4(-fr * d.x, -fr * d.y, -fr * d.z, __int_as_float(q.j));
    }
    }
    if (ENERGY) {
        for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(energy, (double)e);
    }
}
// sumSlotsChunk: a warp a fixed chunk of SCH slots (whatever atoms they belong to), every load issued before the sums,
// which are a segmented shuffle reduction keyed on each slot's atom; the last lane of each atom's run in a pass adds it
// into f atomically (f zeroed beforehand) - an atomic triple a run, not a term. (A thread an atom walking its own slots
// was 45 us on ApoA1; 32 atoms a warp left warps with protein atoms looping long after the rest: 42.)
__global__ void sumSlotsChunk(int nslots, const float4* slot, float4* f) {
    const int b0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * SCH;
    if (b0 < nslots) sumChunk(b0, nslots, slot, f);
}

// OpenMM's CMAPTorsionForce: a term two torsions (atoms a[0..3], a[4..7]) and a map - the energy a bicubic patch in the
// two angles, each in [0, 2 pi), its sixteen coefficients a grid cell (OpenMM's own: CMAPTorsionForceImpl's
// calcMapDerivatives), as OpenMM's kernel evaluates it. A thread a term, forces added atomically (a term a residue: few).
struct CmapTerm { int map; int a[8]; };
struct CmapMap { int offset, size; };   // (offset: the map's first coefficient)
__device__ __forceinline__ float cmapAngle(float3 v0, float3 v1, float3 v2, float3& cp0, float3& cp1) {
    cp0 = cross3(v0, v1); cp1 = cross3(v1, v2);
    const float n0 = dot3(cp0, cp0), n1 = dot3(cp1, cp1), cosang = dot3(cp0, cp1) * rsqrtf(n0 * n1);
    float ang;
    if (cosang > 0.99f || cosang < -0.99f) {   // (near the singularity: by the cross product)
        const float3 cr = cross3(cp0, cp1);
        ang = asinf(fminf(1.f, sqrtf(dot3(cr, cr) / (n0 * n1))));
        if (cosang < 0) ang = 3.14159265358979f - ang;
    } else ang = acosf(cosang);
    ang = dot3(v0, cp1) >= 0 ? ang : -ang;
    return fmodf(ang + 6.28318530717959f, 6.28318530717959f);
}
__device__ __forceinline__ void cmapApply(float dE, float3 v0, float3 v1, float3 v2, float3 cp0, float3 cp1, const int* a, float4* f) {
    const float nc1 = dot3(cp0, cp0), nbc2 = dot3(v1, v1), nbc = sqrtf(nbc2), nc2 = dot3(cp1, cp1), dp = 1.f / nbc2;
    const float fx = -dE * nbc / nc1, fy = dot3(v0, v1) * dp, fz = dot3(v2, v1) * dp, fw = dE * nbc / nc2;
    const float3 f1 = make_float3(fx * cp0.x, fx * cp0.y, fx * cp0.z), f4 = make_float3(fw * cp1.x, fw * cp1.y, fw * cp1.z);
    const float3 d = make_float3(fy * f1.x - fz * f4.x, fy * f1.y - fz * f4.y, fy * f1.z - fz * f4.z);
    addf(f, a[0], f1.x, f1.y, f1.z); addf(f, a[1], d.x - f1.x, d.y - f1.y, d.z - f1.z);
    addf(f, a[2], -d.x - f4.x, -d.y - f4.y, -d.z - f4.z); addf(f, a[3], f4.x, f4.y, f4.z);
}
__global__ void cmapForces(int nterms, const CmapTerm* terms, const CmapMap* maps, const float* coeff, const float4* x, float4* f) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= nterms) return;
    const CmapTerm T = terms[t]; const CmapMap M = maps[T.map];
    const float3 v0a = dvec(x, T.a[0], T.a[1]), v1a = dvec(x, T.a[2], T.a[1]), v2a = dvec(x, T.a[2], T.a[3]);
    const float3 v0b = dvec(x, T.a[4], T.a[5]), v1b = dvec(x, T.a[6], T.a[5]), v2b = dvec(x, T.a[6], T.a[7]);
    float3 c0a, c1a, c0b, c1b;
    const float A = cmapAngle(v0a, v1a, v2a, c0a, c1a), B = cmapAngle(v0b, v1b, v2b, c0b, c1b);
    const float delta = 6.28318530717959f / M.size;
    const int si = min((int)(A / delta), M.size - 1), ti = min((int)(B / delta), M.size - 1);
    const float* c = coeff + M.offset + 16 * (si + M.size * ti);
    const float da = A / delta - si, db = B / delta - ti;
    float dEdA = 0, dEdB = 0;   // E = sum_ij c[4i + j] da^i db^j
#pragma unroll
    for (int i = 3; i >= 0; i--) {
        const float c0 = c[4 * i], c1 = c[4 * i + 1], c2 = c[4 * i + 2], c3 = c[4 * i + 3];
        const float row = ((c3 * db + c2) * db + c1) * db + c0, drow = (3.f * c3 * db + 2.f * c2) * db + c1;
        dEdB = da * dEdB + drow;
        if (i > 0) dEdA = da * dEdA + i * row;
    }
    cmapApply(dEdA / delta, v0a, v1a, v2a, c0a, c1a, T.a, f);
    cmapApply(dEdB / delta, v0b, v1b, v2b, c0b, c1b, T.a + 4, f);
}

// OpenMM's RBTorsionForce: E = sum_n c_n cos^n(psi), psi the torsion less 180 degrees. A thread a term, atomics.
struct RBTerm { int a[4]; float c[6]; };
__global__ void rbForces(int nterms, const RBTerm* terms, const float4* x, float4* f) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= nterms) return;
    const RBTerm T = terms[t];
    const float3 v0 = dvec(x, T.a[0], T.a[1]), v1 = dvec(x, T.a[2], T.a[1]), v2 = dvec(x, T.a[2], T.a[3]);
    float3 c0, c1; const float th = cmapAngle(v0, v1, v2, c0, c1);
    float sp, cp; sincosf(th, &sp, &cp); sp = -sp; cp = -cp;   // psi = theta - pi
    float d = 0, pw = 1;   // dE/dcos = sum n c_n cos^(n-1)
#pragma unroll
    for (int n = 1; n < 6; n++) { d += n * T.c[n] * pw; pw *= cp; }
    cmapApply(-d * sp, v0, v1, v2, c0, c1, T.a, f);
}

// the bonded terms and the exceptions in two passes (termForces, then sumSlots): each term's per-atom forces in slots
// of their own, numbered atom by atom, and every slot's atom
struct TermSet {
    TermBases TB{}; int nTerms = 0, nSlots = 0;
    int* tl = nullptr; ExceptionTerm* x = nullptr; float4* slot = nullptr;
    void build(int n, const std::vector<BondTerm>& hb, const std::vector<AngleTerm>& ha, const std::vector<TorsionTerm>& ht,
               const std::vector<ExceptionTerm>& hx) {
        TB = TermBases{(int)hb.size(), (int)ha.size(), (int)ht.size(), (int)hx.size()};
        nTerms = TB.nb + TB.na + TB.nt + TB.nx;
        // slots numbered kind by kind, atom by atom within a kind (bonded.cuh)
        std::vector<int> tslot; nSlots = 0;
        auto kind = [&](size_t count, int atoms, const std::function<int(size_t, int)>& atomOf) {
            std::vector<int> start(n + 1, 0);
            for (size_t t = 0; t < count; t++) for (int k = 0; k < atoms; k++) start[atomOf(t, k) + 1]++;
            for (int i = 0; i < n; i++) start[i + 1] += start[i];
            for (size_t t = 0; t < count; t++) for (int k = 0; k < atoms; k++) tslot.push_back(nSlots + start[atomOf(t, k)]++);
            nSlots += (int)(count * atoms);
        };
        kind(hb.size(), 2, [&](size_t t, int k) { return k ? hb[t].j : hb[t].i; });
        kind(ha.size(), 3, [&](size_t t, int k) { return k == 0 ? ha[t].i : (k == 1 ? ha[t].j : ha[t].k); });
        kind(ht.size(), 4, [&](size_t t, int k) { return k == 0 ? ht[t].i : (k == 1 ? ht[t].j : (k == 2 ? ht[t].k : ht[t].l)); });
        kind(hx.size(), 2, [&](size_t t, int k) { return k ? hx[t].j : hx[t].i; });
        CK(cudaMalloc(&tl, std::max<size_t>(1, tslot.size()) * 4)); CK(cudaMemcpy(tl, tslot.data(), tslot.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&x, std::max<size_t>(1, hx.size()) * sizeof(ExceptionTerm))); CK(cudaMemcpy(x, hx.data(), hx.size() * sizeof(ExceptionTerm), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&slot, std::max(1, nSlots) * sizeof(float4)));
    }
    void release() { for (void* p : {(void*)tl, (void*)x, (void*)slot}) if (p) cudaFree(p); tl = nullptr; x = nullptr; slot = nullptr; nTerms = nSlots = 0; }
};

}  // namespace omm
