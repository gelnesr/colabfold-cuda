// The constants every short-range kernel reads, and the exception kernel. The pair list and pair kernel are pairlist.cuh.
//
// Coulomb, short range: qq (1 - g(s))/r = qq (1/r - Pg(u)/rc), s = r/rc, u = s^2, g(s) = s Pg(u);
// force/r = qq (1/r^3 + 2 Pg'(u)/rc^3). Pg is a polynomial in u (omm/src/prolate.h) evaluated by Horner in fp32.
#pragma once
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>

namespace omm {

constexpr int NP6 = 12;           // LJPME's direct-space dispersion g(beta r)/r^6 as a polynomial in u (degree 11: ~1e-5 of its largest in fp32
                                  // Horner, its derivative too, for beta rc up to ~2.7)
constexpr int NPG = 8;            // Pg's terms (degree 7 in u): a compile-time count, so Horner unrolls. Degree 7 is the fp32 floor
                                  // (force rel RMS 8e-6 on DHFR against 5e-6 at degree 9; 6e-5 at degree 6)

struct PairConsts {
    float rc, rc2, inv_rc, two_inv_rc3, k_coul;   // k_coul = 138.93545764438198 (OpenMM's ONE_4PI_EPS0)
    float L[3], invL[3];                          // the box's diagonal (a_x, b_y, c_z) and its inverse; with
    float bx, cx, cy;                             // OpenMM's reduced triclinic form's off-diagonal (b = (bx, by, 0), c = (cx, cy, cz),
                                                  // a = (ax, 0, 0); zero: rectangular), and the fractional transform's
    float m10, m20, m21;                          // off-diagonal (f_x = x/ax + y m10 + z m20, f_y = y/by + z m21, f_z = z/cz)
    float gfx, gfy;                               // |grad f_x|, |grad f_y|: a distance's reach in fractional x, y (columns)
    int tric;                                     // off-diagonal nonzero
    int ljpme;                                    // LJPME: the dispersion's long range on a second mesh (geometric C6 = c_i c_j);
    float p6[NP6], dp6s[NP6];                     // a pair inside the cutoff adds C6 g(beta r)/r^6 = C6 p6(u) (dp6s: -2/rc^2 dp6/du, the force
    float inv_rc6;                                // over r), and its energy is shifted by OpenMM's - its LB LJ and C6/rc^6 at the cutoff
    float pg[NPG], dpg[NPG];                      // Pg and dPg/du, lowest first
    float inv_rc2, dpgs[NPG];                     // 1/rc^2; dPg/du times 2/rc^3 (the pair kernel's force term, folded)
    float reach;                                  // the list's reach: the cutoff and the larger skin (read at run time: a
                                                  // barostat squeezing a small box shrinks the skins under a captured graph)
    int lcap;                                     // a group's list room (entries; the list's stride): setSkins
    float colw[2];                                // the columns' widths along x and y (they follow the box: setBox; read at run time
                                                  // so a captured graph survives a box change)
    int swOn; float rsw, invSw;                   // OpenMM's LJ switching function: on, from rsw to rc (invSw = 1 / (rc - rsw))
    int meshOn;                                   // the mesh holds the long range (ESP): an exception gives it back its share of the
                                                  // pair (0: a reaction field - Pg is its polynomial, and an exception is its own term alone)
    int excPBC;                                   // an exception's own term at the nearest image (OpenMM's
                                                  // setExceptionsUsePeriodicBoundaryConditions); 0: at the atoms' own positions
};
__constant__ PairConsts PC;

// the same constants in double, for the double-precision force kernels (a double context, or a tolerance under float's
// reach): the arithmetic's fields, their polynomials to degree 20 (~1e-13 of their largest for split and window shapes
// to 22: float's degree 7 is its own floor). The pair list stays in float - it decides which pairs are near, with a
// skin's slack - and reads PC.
constexpr int NPGD = 21, NP6D = 21;
struct PairConstsD {
    double rc, rc2, inv_rc, inv_rc2, k_coul;
    double L[3], invL[3], bx, cx, cy;
    double pg[NPGD], dpgs[NPGD];
    int swOn; double rsw, invSw;
    int ljpme; double p6[NP6D], dp6s[NP6D], inv_rc6;
    int meshOn, excPBC;
};
__constant__ PairConstsD PCD;
// the constants a precision's kernels read, and their polynomials' lengths
template <class R> struct Cst;
template <> struct Cst<float> {
    static constexpr int NG = NPG, N6 = NP6;
    __device__ static const PairConsts& c() { return PC; }
};
template <> struct Cst<double> {
    static constexpr int NG = NPGD, N6 = NP6D;
    __device__ static const PairConstsD& c() { return PCD; }
};
__device__ __forceinline__ float4 ldgV(const float4* p) { return __ldg(p); }
__device__ __forceinline__ double4 ldgV(const double4* p) { const double2* q = reinterpret_cast<const double2*>(p); const double2 a = __ldg(q), b = __ldg(q + 1); return make_double4(a.x, a.y, b.x, b.y); }
template <class R> struct V4;   // the 4-vector of a precision
template <> struct V4<float> { using t = float4; __device__ static float4 make(float a, float b, float c, float d) { return make_float4(a, b, c, d); } };
template <> struct V4<double> { using t = double4; __device__ static double4 make(double a, double b, double c, double d) { return make_double4(a, b, c, d); } };
template <class R> __device__ __forceinline__ R rsq(R x);
// (flush-to-zero: rsqrtf's own wraps the MUFU in a denormal fixup, three instructions a pair - and a squared distance
// is never denormal; OpenMM builds with fast math, which drops it the same way)
template <> __device__ __forceinline__ float rsq<float>(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
template <> __device__ __forceinline__ double rsq<double>(double x) { return 1.0 / sqrt(x); }
template <int N, class R> __device__ __forceinline__ R hornerT(const R* c, R u) {
    R s = c[N - 1];
#pragma unroll
    for (int j = N - 2; j >= 0; j--) s = s * u + c[j];
    return s;
}
// OpenMM's reduction (wrap3), and i a + j b + k c, at a precision
template <class R> __device__ __forceinline__ void wrap3T(R& dx, R& dy, R& dz) {
    const auto& C = Cst<R>::c();
    R s = rint(dz * C.invL[2]); dz -= s * C.L[2]; dy -= s * C.cy; dx -= s * C.cx;
    s = rint(dy * C.invL[1]); dy -= s * C.L[1]; dx -= s * C.bx;
    s = rint(dx * C.invL[0]); dx -= s * C.L[0];
}
template <class R> __device__ __forceinline__ void latticeT(R i, R j, R k, R& x, R& y, R& z) {
    const auto& C = Cst<R>::c(); x = i * C.L[0] + j * C.bx + k * C.cx; y = j * C.L[1] + k * C.cy; z = k * C.L[2];
}
// OpenMM's switching function at a precision (ljSwitch's)
template <class R> __device__ __forceinline__ void ljSwitchT(R r2, R ir, R& elj, R& frlj) {
    const auto& C = Cst<R>::c();
    if (!C.swOn) return;
    const R r = r2 * ir; if (r <= C.rsw) return;
    const R x = (r - C.rsw) * C.invSw, S = R(1) + x * x * x * (R(-10) + x * (R(15) - R(6) * x)), dS = x * x * (R(-30) + x * (R(60) - R(30) * x)) * C.invSw;
    frlj = frlj * S - elj * dS * ir; elj *= S;
}

template <int N> __device__ __forceinline__ float horner(const float* c, float u) {
    float s = c[N - 1];
#pragma unroll
    for (int j = N - 2; j >= 0; j--) s = fmaf(s, u, c[j]);
    return s;
}
// OpenMM's switching function on a pair's LJ (NonbondedForce.setUseSwitchingFunction): past rsw its energy times
// S = 1 - 10 x^3 + 15 x^4 - 6 x^5, x = (r - rsw) / (rc - rsw); the force over r then fr S - E S' / r. ir = 1 / r
__device__ __forceinline__ void ljSwitch(float r2, float ir, float& elj, float& frlj) {
    if (!PC.swOn) return;
    const float r = r2 * ir; if (r <= PC.rsw) return;
    const float x = (r - PC.rsw) * PC.invSw, S = 1.f + x * x * x * (-10.f + x * (15.f - 6.f * x)), dS = x * x * (-30.f + x * (60.f - 30.f * x)) * PC.invSw;
    frlj = frlj * S - elj * dS * ir; elj *= S;
}
__device__ __forceinline__ float wrap(float d, int k) { return d - PC.L[k] * rintf(d * PC.invL[k]); }   // (rectangular, an axis)
// a displacement's nearest image as OpenMM takes it in a reduced triclinic box: by c along z, then b along y, then a
// along x (each lattice vector's last nonzero component is its own: the first step settles z, the second y) - for
// any box, a rectangular one included
__device__ __forceinline__ void wrap3(float& dx, float& dy, float& dz) {
    float s = rintf(dz * PC.invL[2]); dz -= s * PC.L[2]; dy -= s * PC.cy; dx -= s * PC.cx;
    s = rintf(dy * PC.invL[1]); dy -= s * PC.L[1]; dx -= s * PC.bx;
    s = rintf(dx * PC.invL[0]); dx -= s * PC.L[0];
}
// a position's fractional coordinates (r = f_x a + f_y b + f_z c)
__device__ __forceinline__ float3 fractional(float x, float y, float z) {
    return make_float3(x * PC.invL[0] + y * PC.m10 + z * PC.m20, y * PC.invL[1] + z * PC.m21, z * PC.invL[2]);
}
// i a + j b + k c
__device__ __forceinline__ float3 lattice(float i, float j, float k) {
    return make_float3(i * PC.L[0] + j * PC.bx + k * PC.cx, j * PC.L[1] + k * PC.cy, k * PC.L[2]);
}

// each exception: its own Coulomb (full 1/r) and LJ and, with the mesh, minus the mesh's long-range share of the pair,
// qi qj g(s)/r = qi qj Pg(u)/rc (all of qi qj / r past the cutoff) - all of it at one displacement, as OpenMM takes it
// (measured: the share at the nearest image while the term is at the atoms' own positions is 1.8 kJ/mol off stock on
// DHFR's five far exceptions): the nearest image with excPBC (setExceptionsUsePeriodicBoundaryConditions), else the atoms'
// own positions (spos + img L: OpenMM's default). Indices are the ORIGINAL atom numbers; forces land in sorted order
// through inv.
// with LJPME (sc6: each slot's c), the dispersion mesh's share of the pair given back the same way: + c_i c_j g(beta r)/r^6
// (the polynomial inside the cutoff, the function itself past it: beta = ljBeta)
// a force straight into OpenMM's buffer: 32.32 fixed point, x, y, z blocks pad apart, at OpenMM's index k (the
// all-pairs path in OpenMM: no slots to gather from, so no kernel after the pair kernels)
__device__ __forceinline__ void addFixed(unsigned long long* out, int k, int pad, double x, double y, double z) {
    atomicAdd(out + k, (unsigned long long)__double2ll_rn(x * 4294967296.0));
    atomicAdd(out + k + pad, (unsigned long long)__double2ll_rn(y * 4294967296.0));
    atomicAdd(out + k + 2 * pad, (unsigned long long)__double2ll_rn(z * 4294967296.0));
}
struct FixedOut { unsigned long long* f = nullptr; const int* map = nullptr; int pad = 0; };   // (map: a system atom's OpenMM index; none: the same)

template <class R = float>
__global__ void exceptionForces(int nexc, const int* ei, const int* ej, const float4* eprm, const int* inv,
                                const typename V4<R>::t* spos, const int4* img, typename V4<R>::t* force, double* energy, const float* sc6 = nullptr, float ljBeta = 0.f,
                                FixedOut fo = FixedOut{}) {
    const auto& C = Cst<R>::c(); constexpr int NG = Cst<R>::NG, N6 = Cst<R>::N6;
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    R en = 0;
    if (e < nexc) {
        int a = inv[ei[e]], b = inv[ej[e]];
        const auto pa = spos[a], pb = spos[b]; const float4 pr = eprm[e];       // pr: chargeProd, sigma, epsilon
        R dx = pa.x - pb.x, dy = pa.y - pb.y, dz = pa.z - pb.z;
        if (C.excPBC) wrap3T<R>(dx, dy, dz);
        else { const int4 ia = img[a], ib = img[b]; R tx, ty, tz; latticeT<R>(R(ia.x - ib.x), R(ia.y - ib.y), R(ia.z - ib.z), tx, ty, tz); dx += tx; dy += ty; dz += tz; }
        // (two atoms on one point: nothing, not 0 x inf)
        const R r2 = dx * dx + dy * dy + dz * dz, ir = r2 > R(0) ? rsq<R>(r2) : R(0), ir2 = ir * ir;
        const R qe = C.k_coul * R(pr.x);
        R fr = qe * ir * ir2, ee = qe * ir;
        if (pr.z != 0.f) {
            const R sg = R(pr.y), sr2 = sg * sg * ir2, sr6 = sr2 * sr2 * sr2;
            ee += R(4) * R(pr.z) * (sr6 * sr6 - sr6); fr += R(24) * R(pr.z) * (R(2) * sr6 * sr6 - sr6) * ir2;
        }
        if (C.meshOn) {
            const R qm = C.k_coul * R(pa.w) * R(pb.w);
            if (r2 < C.rc2) {
                const R u = r2 * C.inv_rc2;
                ee -= qm * hornerT<NG>(C.pg, u) * C.inv_rc; fr += qm * hornerT<NG - 1>(C.dpgs, u);   // -d/dr(-qm Pg/rc) = +qm 2r Pg'/rc^3
            } else { ee -= qm * ir; fr -= qm * ir * ir2; }   // past the cutoff g = 1: the mesh holds all of qm/r
        }
        if (sc6) {   // (LJPME: the dispersion mesh's share of the pair given back)
            const R c6 = R(sc6[a]) * R(sc6[b]);
            if (c6 != R(0)) {
                if (r2 < C.rc2) { const R u = r2 * C.inv_rc2; ee += c6 * hornerT<N6>(C.p6, u); fr += c6 * hornerT<N6 - 1>(C.dp6s, u); }
                else {   // g/r^6, g = 1 - e^-x (1 + x + x^2/2), x = (beta r)^2: no cancellation this far out
                    const R x = R(ljBeta) * R(ljBeta) * r2, ex = exp(-x), ir6 = ir2 * ir2 * ir2, g = R(1) - ex * (R(1) + x + R(0.5) * x * x);
                    ee += c6 * g * ir6; fr += c6 * ir6 * ir2 * (R(6) * g - ex * x * x * x);   // -d/dr(g/r^6)/r = (6 g - x^3 e^-x) / r^8
                }
            }
        }
        const R fx = fr * dx, fy = fr * dy, fz = fr * dz;
        en = ee;
        if (fo.f) { addFixed(fo.f, fo.map ? fo.map[ei[e]] : ei[e], fo.pad, fx, fy, fz); addFixed(fo.f, fo.map ? fo.map[ej[e]] : ej[e], fo.pad, -fx, -fy, -fz); }
        else {
            atomicAdd(&force[a].x, fx); atomicAdd(&force[a].y, fy); atomicAdd(&force[a].z, fz);
            atomicAdd(&force[b].x, -fx); atomicAdd(&force[b].y, -fy); atomicAdd(&force[b].z, -fz);
        }
    }
    if (energy) {
        double ed = en;
        for (int o = 16; o; o >>= 1) ed += __shfl_xor_sync(0xffffffffu, ed, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(energy, ed);
    }
}

}  // namespace omm
