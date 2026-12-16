// omm's nonbonded force: the pair list (pairlist.cuh), the pair and exception kernels (shortrange.cuh) and the ESP mesh
// (mesh.cuh), as one object a driver owns. Host side: the parameters, the device buffers, the cuFFT plans.
//
// Order of things. Atoms keep their system order everywhere outside this object; inside, they live in SLOTS (the
// column layout), set at each rebuild. gather() copies the system-order positions into the slots each step, minus the
// periodic image fixed at the rebuild - so a slot's position is continuous between rebuilds and the list's image codes
// stay valid until an atom has moved half the skin (displacement() checks). forces() writes slot-order forces;
// addForces() adds them into a system-order array.
#pragma once
#include "prolate.h"
#include "system.h"
#include "shortrange.cuh"
#include "pairlist.cuh"
#include "mesh.cuh"
#include "sorted.cuh"
#include "allpairs.cuh"
constexpr int SPREAD_CG = 1;   // columns a side of a spread tile
#include <cub/cub.cuh>
#include <cufft.h>
#include <vector>
#include <memory>
#include <algorithm>
#include <cmath>
#include <functional>
#include <cstdio>
#include <cstdarg>
#include <stdexcept>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) omm::fail("%s:%d %s: %s", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); } while (0)

namespace omm {

// the engine's errors (a limit passed, a CUDA call failed) as exceptions: the OpenMM plugin hands them on as OpenMM's,
// omm-md stops with the message
[[noreturn]] inline void fail(const char* fmt, ...) {
    char b[1024]; va_list a; va_start(a, fmt); vsnprintf(b, sizeof b, fmt, a); va_end(a); throw std::runtime_error(b);
}

// per step: the slots' positions from the system-order ones, minus the image fixed at the rebuild; and (one kernel, not
// three memsets) the slot forces, a system-order force array (zero) and the mesh zeroed
constexpr int PBINS = 256;   // the momentum's bins (integrate.cuh)
struct StepStart { int* clear; unsigned long long* step; double* Ptot; int* work = nullptr; double* Pbins = nullptr; int* work2 = nullptr; int cmFreq = 1; };   // the step's bookkeeping, done by thread 0 (clear:
                                                                              // the relist flag and the overflow count)
__global__ void gatherSlots(int nslots, const int* slotAtom, const int4* img, const float4* posq, float4* spos,
                            float4* fslot, int n, float4* f, int ngrid, float* grid, StepStart ss) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s == 0 && ss.work) ss.work[0] = ss.work[1] = 0;   // the list kernels' group counters, for a relist this step
    if (s == 0 && ss.work2) ss.work2[0] = ss.work2[1] = ss.work2[2] = 0;   // (the caller's own: omm-md's bonded kernels')
    if (s == 0 && ss.step) { ss.clear[0] = ss.clear[1] = 0; *ss.step += 1; }
    if (ss.Pbins && blockIdx.x == 0) {   // the last step's momentum: its bins summed (a thread a bin) and zeroed for this step's
        __shared__ double sh[8][3];
        double3 b = make_double3(0, 0, 0);
        if (threadIdx.x < PBINS) { double* q = ss.Pbins + 4 * threadIdx.x; b = make_double3(q[0], q[1], q[2]); q[0] = q[1] = q[2] = 0; }
        for (int o = 16; o; o >>= 1) { b.x += __shfl_xor_sync(0xffffffffu, b.x, o); b.y += __shfl_xor_sync(0xffffffffu, b.y, o); b.z += __shfl_xor_sync(0xffffffffu, b.z, o); }
        if ((threadIdx.x & 31) == 0) { sh[threadIdx.x >> 5][0] = b.x; sh[threadIdx.x >> 5][1] = b.y; sh[threadIdx.x >> 5][2] = b.z; }
        __syncthreads();
        if (threadIdx.x == 0) for (int k = 0; k < 3; k++) { double t = 0; for (int w = 0; w < 8; w++) t += sh[w][k]; ss.Ptot[k] = t; }
        // (cmFreq: the momentum is removed on the steps whose count divides by it alone - OpenMM's CMMotionRemover's frequency)
        if (threadIdx.x == 0 && ss.cmFreq > 1 && ss.step && (*ss.step - 1) % ss.cmFreq != 0) ss.Ptot[0] = ss.Ptot[1] = ss.Ptot[2] = 0;
    }
    if (s < n && f) f[s] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (s < ngrid && grid) grid[s] = 0.f;
    if (s >= nslots) return;
    if (fslot) fslot[s] = make_float4(0.f, 0.f, 0.f, 0.f);
    int a = slotAtom[s]; if (a < 0) return;
    float4 p = posq[a]; int4 m = img[s]; const float3 t = lattice(m.x, m.y, m.z);
    spos[s] = make_float4(p.x - t.x, p.y - t.y, p.z - t.z, p.w);
}
// double precision: the slots' positions in double (posqD: the caller's, system order) and their forces zeroed
__global__ void gatherD(int nslots, const int* slotAtom, const int4* img, const double4* posqD, double4* sposD, double4* fslotD) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    fslotD[s] = make_double4(0, 0, 0, 0);
    const int a = slotAtom[s]; if (a < 0) return;
    const double4 p = posqD[a]; const int4 m = img[s]; double tx, ty, tz; latticeT<double>(m.x, m.y, m.z, tx, ty, tz);
    sposD[s] = make_double4(p.x - tx, p.y - ty, p.z - tz, p.w);
}
// (hs: each atom's half skin into ref.w, where a kernel checking an atom against its reference finds it beside it)
__global__ void recordRef(int n, const float4* posq, float4* ref, const int* when, unsigned* zero, const float* hs = nullptr) {
    if (when && !*when) return;
    int a = blockIdx.x * blockDim.x + threadIdx.x; if (a < n) { float4 p = posq[a]; if (hs) p.w = hs[a]; ref[a] = p; }
    if (a == 0 && zero) *zero = 0;
}
__global__ void recordImages(int nslots, const int* slotAtom, const float4* posq, int4* img, float4* ref, const int* when = nullptr, const float* hs = nullptr) {
    if (when && !*when) return;
    int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    int a = slotAtom[s]; if (a < 0) return;
    float4 p = posq[a]; const float3 f = fractional(p.x, p.y, p.z);
    img[s] = make_int4((int)floorf(f.x), (int)floorf(f.y), (int)floorf(f.z), 0);
    if (hs) p.w = hs[a];
    ref[a] = p;
}
// new LJ parameters into the slots' copy (placeSlots' at a rebuild), its sign - the overflow path's mark - kept
__global__ void slotLJ(int n, const int* inv, const float2* lj, float2* slj) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x; if (a >= n) return;
    float2* p = slj + inv[a]; const float2 v = lj[a];
    p->x = __uint_as_float(__float_as_uint(v.x) | (__float_as_uint(p->x) & 0x80000000u)); p->y = v.y;
}
// the largest squared displacement since the rebuild, over a bound: a flag (the list is no longer good)
__global__ void displacementCheck(int n, const float4* posq, const float4* ref, float limit2, int* flag) {
    int a = blockIdx.x * blockDim.x + threadIdx.x; if (a >= n) return;
    float4 p = posq[a], r = ref[a];
    float dx = p.x - r.x, dy = p.y - r.y, dz = p.z - r.z;
    if (dx * dx + dy * dy + dz * dz > limit2) atomicOr(flag, 1);
}
__global__ void addSlotForces(int nslots, const int* slotAtom, const float4* fslot, float4* f) {
    int s = blockIdx.x * blockDim.x + threadIdx.x; if (s >= nslots) return;
    int a = slotAtom[s]; if (a < 0) return;
    float4 g = fslot[s], h = f[a];
    f[a] = make_float4(h.x + g.x, h.y + g.y, h.z + g.z, 0.f);
}

struct NonbondedParams {
    double c = 9.99;      // the split's shape
    int degree = 7;       // Pg's degree (must be NPG - 1)
    double skin = 0.05;   // nm past the cutoff a list holds between two heavy atoms...
    double skinH = 0.15;  // ...and between two hydrogens (a pair takes the mean of its atoms' skins). A hydrogen moves ~3.5x
                          // as fast as a heavy atom (DHFR, max over atoms: 0.053 against 0.015 nm in 4 steps), and an atom
                          // triggers the rebuild at half its own skin

    double colw = 0.45;   // column width, nm
    int P = 5;            // window points a dimension (5 or 6)
    double c1 = 12.0;     // the window's shape
    int nf = 0;           // mesh points along every axis (0: along each, ceil(c L_k / (pi rc)) rounded up to 2,3,5,7-smooth)
    bool sorted = false;  // no pair list: the columns re-sorted every step and the pairs found from them (sorted.cuh)
    double switchDist = -1; // OpenMM's LJ switching function from here to the cutoff (nm; negative: none)
    bool reactionField = false; double rfDielectric = 78.3;   // no mesh: OpenMM's reaction field (CutoffPeriodic) for the Coulomb
    bool excPBC = true;   // the exceptions' own terms at the nearest image (OpenMM's default is not: false)
    bool allPairs = false; // every pair, no cutoff, no images (OpenMM's NoCutoff: allpairs.cuh) - no list, no mesh, no box
    bool allPairsCut = false;   // ...within the cutoff, the reaction field's (a small CutoffNonPeriodic system: no list)
    bool dbl = false;   // double precision: the forces' arithmetic in double (positions, pairs, exceptions, the mesh); the list in float
    bool ljpme = false; double ljBeta = 0;   // OpenMM's LJPME: the dispersion's long range on a second mesh, Ewald's split at beta (1/nm)
    bool ljShiftAtBeta = false;             // the energy shift's C6 g(beta rc)/rc^6 (OpenMM's at a given beta); else C6/rc^6 (its limit)
    bool internalBox = false; // a non-periodic system (CutoffNonPeriodic) in a box no image comes within the cutoff of: the
                              // caller sets fallback (device) for an evaluation whose atoms have spread past that, and the
                              // pairs are allPairForces' then, from sysPos (the system-order positions)
};

// the influence function at a box: G = k_coul 4 pi / k^2 chihat(|k| rc) / (V (W_x W_y W_z)^2) (k = 0: zero), W the window's
// transform along each of the mesh's axes in mesh units (w1: (P/2) chihat), k the reciprocal lattice's: 2 pi M m for
// the mesh frequency m (M the fractional transform, lower triangular: M00 = 1/ax; M10, M11; M20, M21, M22) - a
// rectangular box's k = 2 pi m / L. The split's transform by its quadrature (qa: weights times psi / mass, then qx: nodes)
// LJPME's dispersion mesh: E = -1/2 sum_ij c_i c_j sum_images g(beta r)/r^6 in reciprocal space is
// 1/2 sum_k G6 |B|^2 with G6 = -(pi^3/2 beta^3 / V) f(|k| / 2 beta) / (W_x W_y W_z)^2, f(b) = ((1 - 2 b^2) e^-b^2 +
// 2 b^3 sqrt(pi) erfc(b)) / 3 - k = 0 included (f = 1/3: OpenMM's -pi^3/2 beta^3 / 6V (sum c)^2)
// a box held on the device (B: the diagonal a_x, b_y, c_z, then the off-diagonal b_x, c_x, c_y - a barostat's move
// inside a graph, where the host's values are the capture's): its fractional transform and inverse volume
__device__ __forceinline__ void boxTransform(const double* B, double& M00, double& M10, double& M11, double& M20, double& M21, double& M22, double& invV) {
    M00 = 1 / B[0]; M11 = 1 / B[1]; M22 = 1 / B[2];
    M10 = -B[3] / (B[0] * B[1]); M20 = (B[3] * B[5] - B[1] * B[4]) / (B[0] * B[1] * B[2]); M21 = -B[5] / (B[1] * B[2]);
    invV = 1 / (B[0] * B[1] * B[2]);
}
// a rectangular box's influence function is even in each mesh frequency (|k| and the window's transform are): a quarter
// of the wavevectors computed - x and y up to half their counts - and each written to its mirrors (a barostat's trial
// box asks for the function every move: 43 us of DHFR's)
template <class T> __device__ __forceinline__ void influenceMirror(T* G, T g, int x, int y, int z, int nx, int ny, int nh) {
    const int mx = (nx - x) % nx, my = (ny - y) % ny;
    if (mx != x) G[((size_t)mx * ny + y) * nh + z] = g;
    if (my != y) G[((size_t)x * ny + my) * nh + z] = g;
    if (mx != x && my != y) G[((size_t)mx * ny + my) * nh + z] = g;
}
// ...and the constants that follow a box, written where the kernels read them (setBox's, on the device: the symbols'
// addresses - a later kernel of the same graph reads what this one wrote)
__global__ void boxConsts(const double* B, PairConsts* pc, PairConstsD* pcd, MeshConsts* mc, MeshConstsD* mcd, int ncx, int ncy, int n0, int n1, int n2) {
    double M00, M10, M11, M20, M21, M22, invV; boxTransform(B, M00, M10, M11, M20, M21, M22, invV);
    for (int k = 0; k < 3; k++) { pc->L[k] = (float)B[k]; pc->invL[k] = (float)(1 / B[k]); }
    pc->colw[0] = (float)(B[0] / ncx); pc->colw[1] = (float)(B[1] / ncy);
    pc->bx = (float)B[3]; pc->cx = (float)B[4]; pc->cy = (float)B[5]; pc->tric = B[3] != 0 || B[4] != 0 || B[5] != 0;
    pc->m10 = (float)M10; pc->m20 = (float)M20; pc->m21 = (float)M21;
    pc->gfx = (float)sqrt(M00 * M00 + M10 * M10 + M20 * M20); pc->gfy = (float)sqrt(M11 * M11 + M21 * M21);
    if (pcd) { for (int k = 0; k < 3; k++) { pcd->L[k] = B[k]; pcd->invL[k] = 1 / B[k]; } pcd->bx = B[3]; pcd->cx = B[4]; pcd->cy = B[5]; }
    if (mc) { mc->tm[0] = (float)(n0 * M00); mc->tm[1] = (float)(n0 * M10); mc->tm[2] = (float)(n1 * M11); mc->tm[3] = (float)(n0 * M20); mc->tm[4] = (float)(n1 * M21); mc->tm[5] = (float)(n2 * M22); }
    if (mcd) { mcd->tm[0] = n0 * M00; mcd->tm[1] = n0 * M10; mcd->tm[2] = n1 * M11; mcd->tm[3] = n0 * M20; mcd->tm[4] = n1 * M21; mcd->tm[5] = n2 * M22; }
}
template <class T>
__global__ void influence6(int nx, int ny, int nz, double M00, double M10, double M11, double M20, double M21, double M22, double beta, double invV,
                           const double* w1, T* G, const double* B = nullptr) {
    const int nh = nz / 2 + 1, i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= nx * ny * nh) return;
    if (B) boxTransform(B, M00, M10, M11, M20, M21, M22, invV);
    const int z = i % nh, y = (i / nh) % ny, x = i / (nh * ny);
    const bool rect = M10 == 0 && M20 == 0 && M21 == 0; if (rect && (x > nx / 2 || y > ny / 2)) return;   // (influenceMirror)
    const int fx = x <= nx / 2 ? x : x - nx, fy = y <= ny / 2 ? y : y - ny;
    const double kx = M00 * fx, ky = M10 * fx + M11 * fy, kz = M20 * fx + M21 * fy + M22 * z, k = 2 * M_PI * sqrt(kx * kx + ky * ky + kz * kz);
    const double b = k / (2 * beta), f = ((1 - 2 * b * b) * exp(-b * b) + 2 * b * b * b * sqrt(M_PI) * erfc(b)) / 3;
    const double Wk = w1[x] * w1[nx + y] * w1[nx + ny + z];
    const T g = (T)(-pow(M_PI, 1.5) * beta * beta * beta * invV * f / (Wk * Wk));
    G[i] = g; if (rect) influenceMirror(G, g, x, y, z, nx, ny, nh);
}
// LJPME's direct-space term g(beta r)/r^6 (g = 1 - e^-x (1 + x + x^2/2), x = (beta r)^2) as a polynomial in u = r^2/rc^2,
// fitted by Chebyshev interpolation in u and returned as monomials (as Prolate's psi): g/r^6 = beta^6 e^-x sum_k>=3
// x^(k-3)/k!, summed directly (no cancellation at small x)
inline std::vector<double> fitP6(double beta, double rc, int K = NP6) {
    auto f = [&](double u) { const double x = beta * beta * rc * rc * u; double t = 1.0 / 6, sum = 0; for (int j = 0; j < 80; j++) { sum += t; t *= x / (j + 4); } return std::pow(beta, 6) * std::exp(-x) * sum; };
    std::vector<double> fv(K), ch(K, 0.0), a(K, 0.0), T0(K, 0.0), T1(K, 0.0), T2(K);
    for (int j = 0; j < K; j++) fv[j] = f(0.5 * (std::cos(M_PI * (j + 0.5) / K) + 1));
    for (int m = 0; m < K; m++) { double s = 0; for (int j = 0; j < K; j++) s += fv[j] * std::cos(M_PI * m * (j + 0.5) / K); ch[m] = s * (m == 0 ? 1.0 : 2.0) / K; }
    T0[0] = 1; T1[0] = -1; T1[1] = 2;
    for (int j = 0; j < K; j++) a[j] += ch[0] * T0[j] + ch[1] * T1[j];
    for (int m = 2; m < K; m++) { for (int j = 0; j < K; j++) T2[j] = -2 * T1[j] - T0[j] + (j ? 4 * T1[j - 1] : 0); for (int j = 0; j < K; j++) a[j] += ch[m] * T2[j]; T0 = T1; T1 = T2; }
    return a;
}
// each slot's LJPME coefficient (c = 2 sqrt(eps) sigma^3, system order) into its slot
__global__ void slotC6(int n, const int* inv, const float* c6, float* sc6, const int* when = nullptr) {
    if (when && !*when) return;
    const int a = blockIdx.x * blockDim.x + threadIdx.x; if (a < n) sc6[inv[a]] = c6[a];
}
// (INFL lanes a wavevector, each a share of the quadrature's nodes, summed across them: one thread a wavevector was a
// chain of 48 cosines in double - 42 us on DHFR's mesh however few the wavevectors, a barostat's trial box's every move)
constexpr int INFL = 8;
template <class T>
__global__ void influence(int nx, int ny, int nz, double M00, double M10, double M11, double M20, double M21, double M22, double rc, double invV,
                          const double* quad, int nq, const double* w1, T* G, const double* B = nullptr) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x, sub = t % INFL, nh = nz / 2 + 1, i = t / INFL;   // (a wavevector's lanes are in one warp: 256 a block)
    if (B) boxTransform(B, M00, M10, M11, M20, M21, M22, invV);
    const int z = i % nh, y = (i / nh) % ny, x = i / (nh * ny);
    const bool rect = M10 == 0 && M20 == 0 && M21 == 0;
    const int fx = x <= nx / 2 ? x : x - nx, fy = y <= ny / 2 ? y : y - ny;
    const double kx = M00 * fx, ky = M10 * fx + M11 * fy, kz = M20 * fx + M21 * fy + M22 * z, k2 = 4 * M_PI * M_PI * (kx * kx + ky * ky + kz * kz);
    // (every lane reaches the sum below: a wavevector past the mesh, or a rectangular box's mirrored one - influenceMirror -
    // adds nothing and writes nothing)
    const bool live = i < nx * ny * nh && !(rect && (x > nx / 2 || y > ny / 2));
    const double kr = sqrt(k2) * rc; double ch = 0;
    if (live && k2 != 0) for (int q = sub; q < nq; q += INFL) ch += quad[q] * cos(kr * quad[nq + q]);
    for (int o = 1; o < INFL; o <<= 1) ch += __shfl_xor_sync(0xffffffffu, ch, o);
    if (sub || !live) return;
    if (k2 == 0) { G[i] = 0.f; return; }   // (x = y = z = 0: no mirror)
    const double Wk = w1[x] * w1[nx + y] * w1[nx + ny + z];
    const T g = (T)(138.93545764438198 * 4 * M_PI / k2 * ch * invV / (Wk * Wk));
    G[i] = g; if (rect) influenceMirror(G, g, x, y, z, nx, ny, nh);
}

// the CUDA context current around a cuFFT plan's creation or destruction kept as it was: cufftDestroy (CUDA 11.8's
// cuFFT, on an A100) leaves the device's primary context current instead of the caller's - on a GPU in
// exclusive-process mode refused ("busy or unavailable", at the next runtime call), elsewhere a second context made on
// the device. Put back, and the runtime's error from it cleared. Through the driver's calls, which the OpenMM plugin
// sets (omm-md, one context and no libcuda, leaves them unset)
inline int (*ctxGet)(void**) = nullptr; inline int (*ctxSet)(void*) = nullptr;
struct KeepContext {
    void* c = nullptr;
    KeepContext() { if (ctxGet) ctxGet(&c); }
    ~KeepContext() { void* now = nullptr; if (ctxGet && ctxGet(&now) == 0 && now != c) { ctxSet(c); cudaGetLastError(); } }
};
struct Nonbonded {
    // every device allocation but the lists' (allocLists frees and remakes those), freed with the engine (an OpenMM force
    // builds a new one when a non-periodic system outgrows its internal box)
    std::vector<void*> allocs;
    template <class T> cudaError_t dmalloc(T** p, size_t bytes) { const cudaError_t e = cudaMalloc(p, bytes); if (e == cudaSuccess) allocs.push_back((void*)*p); return e; }
    Nonbonded() = default; Nonbonded(const Nonbonded&) = delete; Nonbonded& operator=(const Nonbonded&) = delete;
    ~Nonbonded() {
        for (void* p : allocs) cudaFree(p);
        if (list) cudaFree(list); if (lexcl) cudaFree(lexcl);
        if (hPC) cudaFreeHost(hPC); if (hMC) cudaFreeHost(hMC); if (hPCD) cudaFreeHost(hPCD); if (hMCD) cudaFreeHost(hMCD);
        { KeepContext keep; if (fwd) cufftDestroy(fwd); if (inv_) cufftDestroy(inv_); }
        for (cudaStream_t q : {sMesh, sExc, sOvf}) if (q) cudaStreamDestroy(q);
        for (cudaEvent_t e : {evFork, evMesh, evExc, evFlip, evOvf}) if (e) cudaEventDestroy(e);
    }
    NonbondedParams prm;
    int* ovWork = nullptr; int ovBlocks = 0;   // overflowForces' atom counter and grid (4 blocks an SM)
    int lb1 = 0, lb2 = 0; int* work = nullptr; bool fetch = false;   // the list kernels' grids (as many blocks as the device holds) and their group counters
    int nm[3] = {0, 0, 0}; size_t ngrid = 0;
    std::unique_ptr<Prolate> winP, splitP;       // the window and the split (setBox recomputes the influence function from them)
    double* dQuad = nullptr; double* dW1 = nullptr; int nquad = 0; double qsum = 0;
    // the constants (PC, MC) as this engine has them, whole, in pinned memory: every change goes here and is uploaded
    // from here (asynchronously: alive till it lands) - and uploadConsts() puts them back, for an engine sharing a CUDA
    // context's constants with another (two omm forces in one OpenMM context), at the start of each of its evaluations
    PairConsts* hPC = nullptr; MeshConsts* hMC = nullptr;
    PairConstsD* hPCD = nullptr; MeshConstsD* hMCD = nullptr;   // (the double kernels': uploaded with PC, MC)
    void uploadPC(cudaStream_t st) { CK(cudaMemcpyToSymbolAsync(PC, hPC, sizeof(PairConsts), 0, cudaMemcpyHostToDevice, st)); }
    void uploadConsts(cudaStream_t st) { uploadPC(st); CK(cudaMemcpyToSymbolAsync(MC, hMC, sizeof(MeshConsts), 0, cudaMemcpyHostToDevice, st)); if (prm.dbl) uploadD(st); }
    void uploadD(cudaStream_t st) { CK(cudaMemcpyToSymbolAsync(PCD, hPCD, sizeof(PairConstsD), 0, cudaMemcpyHostToDevice, st)); CK(cudaMemcpyToSymbolAsync(MCD, hMCD, sizeof(MeshConstsD), 0, cudaMemcpyHostToDevice, st)); }
    // double precision's buffers: the slots' positions and forces in double, the meshes, their spectra and influence
    double4 *sposD = nullptr, *fslotD = nullptr; const double4* sysPosD = nullptr;
    double *gridD = nullptr, *GD = nullptr, *grid6D = nullptr, *G6D = nullptr; cufftDoubleComplex *specD = nullptr, *spec6D = nullptr;
    std::vector<double> hostW1, chiW;
    int ncx = 0, ncy = 0;                      // columns along x and y
    int n = 0, nexc = 0, ncols = 0, maxSlots = 0, maxGroups = 0, nspec = 0, Wsub = 0, margin = 0, ngc = 0, tileW = 0;
    size_t tileBytes = 0; bool tileless = false;   // (tileless: the spread without tiles, spreadDirect)
    int lcap = 0;   // a group's list room (PC.lcap): setSkins
    void allocLists() { if (list) { CK(cudaFree(list)); CK(cudaFree(lexcl)); } const size_t m = prm.sorted ? 1 : (size_t)maxGroups * lcap; CK(cudaMalloc(&list, m * 4)); CK(cudaMalloc(&lexcl, m * sizeof(Mask))); }
    float colwx = 0, colwy = 0, reach = 0;                    // reach: cutoff + the largest skin (the searches' bound)
    std::vector<float> halfSkinH; float* halfSkin = nullptr; float* shalf = nullptr; float4* brec = nullptr;   // a half skin an atom; by slot; the slots' build records (groupBoxes)
    double box[3] = {0, 0, 0}, off[3] = {0, 0, 0}, rc = 0, eSelf = 0, eBg = 0, chi0 = 0;   // off: the triclinic box's b_x, c_x, c_y
    // the fractional transform's off-diagonal and the box's widths between its faces (along grad f: a rectangular box's L)
    double m10() const { return -off[0] / (box[0] * box[1]); }
    double m20() const { return (off[0] * off[2] - box[1] * off[1]) / (box[0] * box[1] * box[2]); }
    double m21() const { return -off[2] / (box[1] * box[2]); }
    double width(int k) const { return k == 0 ? 1 / std::sqrt(1 / (box[0] * box[0]) + m10() * m10() + m20() * m20()) : k == 1 ? 1 / std::sqrt(1 / (box[1] * box[1]) + m21() * m21()) : box[2]; }
    bool triclinic() const { return off[0] != 0 || off[1] != 0 || off[2] != 0; }
    // device
    float2* lj = nullptr; float4* eprm = nullptr; int *ei = nullptr, *ej = nullptr, *exStart = nullptr, *exList = nullptr;
    int *idx = nullptr, *order = nullptr, *inv = nullptr;
    unsigned *ckey = nullptr, *cskey = nullptr; int* slotOff = nullptr;   // slotOff: each sorted atom's slot in its column
    int *colCount = nullptr, *colPad = nullptr, *colStart = nullptr, *colPadStart = nullptr, *colPadEnd = nullptr, *colCursor = nullptr;
    int *colPadStartN = nullptr, *colPadEndN = nullptr, *layGood = nullptr;   // (a rebuild's layout before it is taken: layoutCommit;
                                                                             // layGood[0] taken, [1] not - then relistIfNotTaken)
    void relistIfNotTaken(const float4* posq, cudaStream_t st) { if (!sorted && !prm.allPairs) relist(posq, st, layGood + 1, nullptr); }
    unsigned* bkey = nullptr; int* border = nullptr; int* exSlot = nullptr; int2* exGroup = nullptr; unsigned long long* exBloom = nullptr;
    int *gcand = nullptr, *gnc = nullptr, *zbin = nullptr;         // the list build's candidate groups (phase 1 -> phase 2)
    float4* sortRef = nullptr; unsigned* driftBits = nullptr; unsigned* maxHz = nullptr; float* sortZ = nullptr;   // positions at the last re-sort; the largest drift since (float bits)
    int *slotAtom = nullptr, *list = nullptr, *llen = nullptr, *ovf = nullptr, *spov = nullptr, *moved = nullptr;
    int* blown = nullptr;   // set by the caller's kernel that hands positions in: one was not finite, or far from where the list has it (checkFlags fails)
    Mask* lexcl = nullptr;
    int4* img = nullptr; float4 *spos = nullptr, *fslot = nullptr, *ref = nullptr; GBox* gbox = nullptr;
    float2* slj = nullptr;
    float *grid = nullptr, *G = nullptr; cufftComplex* spec = nullptr; cufftHandle fwd = 0, inv_ = 0;
    double* energy = nullptr;
    void* tmp = nullptr; size_t tmpb = 0;
    cudaStream_t sMesh = nullptr, sExc = nullptr, sOvf = nullptr; cudaEvent_t evFork = nullptr, evMesh = nullptr, evExc = nullptr, evFlip = nullptr, evOvf = nullptr;
    std::function<void(cudaStream_t)> extra;     // more work for the exception stream (omm-md: the bonded forces)
    std::function<void(cudaStream_t, bool)> besidePairs;   // (a caller's work forked from the pairs' stream just before the pair kernel - after the relist - and joined by afterPairs)
    // run on the main stream after the mesh and exception branches have forked, before the pairs: a step's relist, so
    // its kernels (or their early exits) overlap the mesh instead of holding it up
    std::function<void(cudaStream_t)> beforePairs;
    std::function<void(cudaStream_t, bool)> afterPairs;
    std::function<bool(cudaStream_t, bool)> ownPairs;   // (a caller's kernel in place of the plain float pair kernel - the same pairs and terms, with its own: true when it ran)
    // (a caller's Lennard-Jones table by class, in the pair kernel's own pass - groupForcesT's TAB: the table, each slot's class, the classes a side; null: none)
    const float2* ljTab = nullptr; const int* ljCls = nullptr; int ljNc = 0;   // (a caller's own pair terms over the list as the pair kernel has it: after it, on its stream; with the energy)
    // ...or ahead of the fork, the mesh and the exceptions waiting for it (forces(), single precision): the pairs then
    // start sooner and the mesh runs beside them. Under OpenMM (OmmForce.cu), whose bonded kernel is held until the
    // relist is in: ApoA1 540 -> 557 ns/day, Cellulose and STMV +0.5% and +0.2%, DHFR and JAC -1%; omm-md, whose bonded
    // terms are on the exception stream, loses by it at every size (ApoA1 587 -> 550)
    bool relistFirst = false;
    const int* overflow = nullptr;               // a step's flags (relist, count, the overflow atoms: pairlist.cuh): set, the
                                                 // overflow atoms leave the pair kernel for overflowForces this step
    int ovCap = EXCAP;                           // ...at most this many (omm-md chooses it by timing; 0: relist at the first)
    // the sorted layout (sorted.cuh): a column's cap of slots, the column reach of the pair search, the counts, the
    // inboxes, the other slot -> atom buffer (the sort writes one from the other, the two swapping each step), the per-atom
    // and per-slot exclusion masks, the z index
    bool sorted = false; int cap = 0, Rcol = 0;
    int *colN = nullptr, *inbox = nullptr, *inboxN = nullptr, *slotAtomB = nullptr, *szbin = nullptr;
    unsigned long long *exm = nullptr, *sexm = nullptr;
    void sortStep(const float4* posq, cudaStream_t st) {
        sortOut<<<(maxSlots + 255) / 256, 256, 0, st>>>(maxSlots, cap, ncx, ncy, colN, slotAtom, posq, inbox, inboxN, ovf);
        sortIn<<<ncols, 256, 0, st>>>(cap, ncx, ncy, colN, slotAtom, slotAtomB, posq, lj, exm, inbox, inboxN, spos, slj, sexm, inv, fslot, szbin, colPadStart, colPadEnd, ovf);
        // (copied back rather than swapped: a captured graph holds the pointers it was captured with, and a sort outside it - a
        // report's force evaluation - would leave the two out of step)
        CK(cudaMemcpyAsync(slotAtom, slotAtomB, (size_t)maxSlots * 4, cudaMemcpyDeviceToDevice, st));
    }
    bool meshOn() const { return !prm.reactionField && !prm.allPairs; }   // (the long range on a mesh: ESP)
    int T = 0, apGrid = 0, apRun = 1; int* excIdx = nullptr; unsigned* excMask = nullptr;   // all pairs: tiles a side, the grid, the exclusion masks (allpairs.cuh)
    int* fallback = nullptr; const float4* sysPos = nullptr;
    // groups whose list overflowed its room (pairlist.cuh: their pairs computed directly) and the room they wanted; the
    // arguments of that direct path (on the device: the pair kernel takes a pointer)
    int* govf = nullptr; DirectArgs* dDirect = nullptr;
    DirectArgs directArgs() const { return DirectArgs{ncx, ncy, driftBits, maxHz, sortZ, zbin, colPadStart, colPadEnd, spos, slj, slotAtom, exStart, exList, sc6, sposD, exBloom}; }
    // LJPME: each atom's c (system order) and each slot's, the second mesh, its influence function, its self energy
    float *c6 = nullptr, *sc6 = nullptr, *grid6 = nullptr, *G6 = nullptr; cufftComplex* spec6 = nullptr; double eSelf6 = 0;
    std::vector<float> hostC6;
    void c6Totals(const std::vector<double>& sig, const std::vector<double>& eps) {   // (c into hostC6, and the self energy)
        hostC6.resize(n); double s2 = 0;
        for (int i = 0; i < n; i++) { const double c = 2 * std::sqrt(eps[i]) * sig[i] * sig[i] * sig[i]; hostC6[i] = (float)c; s2 += c * c; }
        eSelf6 = std::pow(prm.ljBeta, 6) / 12 * s2;   // (the mesh's self interaction, -c^2 beta^6 / 12 an atom, given back)
    }                    // (internalBox: the caller's flag, its system-order positions)
    void allPairSetup(const HostSystem& hs) {
        T = (n + 31) / 32;
        std::vector<int> xi; std::vector<unsigned> xm; allPairMasks(n, hs.ei, hs.ej, xi, xm); if (xm.empty()) xm.push_back(0u);
        CK(dmalloc(&excIdx, xi.size() * 4)); CK(cudaMemcpy(excIdx, xi.data(), xi.size() * 4, cudaMemcpyHostToDevice));
        CK(dmalloc(&excMask, xm.size() * 4)); CK(cudaMemcpy(excMask, xm.data(), xm.size() * 4, cudaMemcpyHostToDevice));
        int dev = 0, sms = 0, occ = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, allPairForces<false, false>, 128, 0));
        apGrid = std::max(1, std::min(sms * occ, (int)(((long long)T * (T + 1) / 2 + 3) / 4)));   // (a warp a tile pair, the device's worth at most)
        // a warp a run of apRun tile pairs along a row when there are eight runs a warp or more (one force atomic a run for
        // the i atoms, not one a tile: 23,558 atoms 230 -> 254 Gpair/s at 8 on an A100), one tile pair a warp otherwise
        // (2,489 atoms: 106 Gpair/s at 1, 76 at 8 - too few runs to fill the device)
        apRun = 1;
        for (int S : {8, 4, 2}) if ((long long)T * ((T + S - 1) / S) / 2 >= 8LL * apGrid * 4) { apRun = S; break; }
        CK(dmalloc(&fallback, 4)); CK(cudaMemset(fallback, 0, 4));
    }
    bool exceptionsHere = true;
    bool sharedConsts = false;                   // another engine shares this CUDA context's constants (uploadConsts)                  // false: the caller computes the exceptions (omm-md: by atom, with the bonded terms)

    // the slots a layout of these positions (system order, x y z) closes early at gaps (layoutColumns' rule): each column
    // padded to whole groups, a group closed early at a gap in z - setup allocates for twice this; a host-side check of
    // whether a layout still fits (cz: each column's z, if wanted)
    long earlySlots(const std::vector<double>& pos, std::vector<std::vector<float>>* czOut = nullptr) const {
        std::vector<std::vector<float>> cz(ncols);
        for (int i = 0; i < n; i++) {   // (fractional, as columnKeys)
            const double x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
            if (!(std::isfinite(x) && std::isfinite(y) && std::isfinite(z))) omm::fail("omm: particle %d's position is not a number (%g %g %g)", i, x, y, z);   // (a column index from one: an illegal address)
            double f[3] = {x / box[0] + y * m10() + z * m20(), y / box[1] + z * m21(), z / box[2]};
            for (int k = 0; k < 3; k++) f[k] -= std::floor(f[k]);
            int cx = std::min(ncx - 1, (int)(f[0] * ncx)), cy = std::min(ncy - 1, (int)(f[1] * ncy));
            cz[cx * ncy + cy].push_back((float)(f[2] * box[2]));
        }
        long early = 0;
        for (auto& v : cz) {
            std::sort(v.begin(), v.end()); int k = 0; float z0 = 0, zp = 0;
            for (float z : v) { if (k == GS) k = 0; else if (k > 0 && (z - zp > ZGAP || z - z0 > ZSPAN)) { early += GS - k; k = 0; } if (k == 0) z0 = z; zp = z; k++; }
        }
        if (czOut) *czOut = std::move(cz);
        return early;
    }
    // whether these positions' layout fits the slots (and no column is past the sort's COLMAX)
    bool layoutFits(const std::vector<double>& pos) const {
        std::vector<std::vector<float>> cz; const long early = earlySlots(pos, &cz);
        for (auto& v : cz) if (v.size() > COLMAX) return false;
        return n + (long)(GS - 1) * ncols + early <= maxSlots;
    }
    void setup(const HostSystem& hs, const NonbondedParams& p) {
        prm = p; n = hs.n; nexc = hs.nexc; rc = hs.cutoff;
        for (int k = 0; k < 3; k++) { box[k] = hs.box[k]; off[k] = hs.boxOff[k]; }   // (OpenMM's reduced form: a along x, b in x y)
        if (p.sorted && triclinic()) { omm::fail("omm: the sorted layout takes a rectangular box"); }

        if (!(p.P == 5 || p.P == 6 || (p.dbl && (p.P == 8 || p.P == 10)))) omm::fail("omm: the window takes 5 or 6 points (8 or 10 in double), not %d", p.P);
        Prolate S(p.c, 48, p.degree);
        auto pg = S.pg();
        if ((int)pg.size() != NPG) { omm::fail("omm: --degree must be %d (the kernels' NPG - 1)", NPG - 1); }
        PairConsts pc{};
        pc.rc = rc; pc.rc2 = rc * rc; pc.inv_rc = 1 / rc; pc.two_inv_rc3 = 2 / (rc * rc * rc); pc.k_coul = 138.93545764438198f;
        if (p.switchDist >= 0) {
            if (p.switchDist >= rc) { omm::fail("omm: the switching distance %.4f nm is not under the cutoff %.4f", p.switchDist, rc); }
            pc.swOn = 1; pc.rsw = (float)p.switchDist; pc.invSw = (float)(1 / (rc - p.switchDist));
        }
        for (int k = 0; k < 3; k++) { pc.L[k] = hs.box[k]; pc.invL[k] = 1 / hs.box[k]; }
        // a reaction field in the same form: qq (1/r + krf r^2 - crf) = qq (1/r - Pg(u)/rc) with Pg = rc crf - krf rc^3 u
        if (p.reactionField) {
            const double er = p.rfDielectric, krf = (er - 1) / ((2 * er + 1) * rc * rc * rc), crf = 1 / rc + krf * rc * rc;
            std::fill(pg.begin(), pg.end(), 0.0); pg[0] = rc * crf; pg[1] = -krf * rc * rc * rc;
        }
        pc.meshOn = meshOn(); pc.excPBC = p.excPBC && !p.allPairs;
        if (p.ljpme) {
            const auto a6 = fitP6(p.ljBeta, rc);
            pc.ljpme = 1; double p1 = 0; for (int j = NP6 - 1; j >= 0; j--) p1 = p1 * 1 + a6[j];   // (p6 at u = 1: g(beta rc)/rc^6)
            pc.inv_rc6 = (float)(p.ljShiftAtBeta ? p1 : std::pow(rc, -6));
            for (int j = 0; j < NP6; j++) { pc.p6[j] = (float)a6[j]; if (j) pc.dp6s[j - 1] = (float)(-2 / (rc * rc) * j * a6[j]); }
        }
        for (int j = 0; j < NPG; j++) { pc.pg[j] = pg[j]; if (j) { pc.dpg[j - 1] = j * pg[j]; pc.dpgs[j - 1] = (float)(j * pg[j] * 2 / (rc * rc * rc)); } }
        pc.inv_rc2 = 1 / (rc * rc);
        CK(cudaMallocHost(&hPC, sizeof(PairConsts))); CK(cudaMallocHost(&hMC, sizeof(MeshConsts))); *hMC = MeshConsts{};
        *hPC = pc; uploadPC(0); CK(cudaStreamSynchronize(0));
        CK(cudaMallocHost(&hPCD, sizeof(PairConstsD))); CK(cudaMallocHost(&hMCD, sizeof(MeshConstsD))); *hPCD = PairConstsD{}; *hMCD = MeshConstsD{};
        if (p.dbl) {   // the double kernels' constants: the split to degree 20 (or the reaction field's), LJPME's term likewise
            PairConstsD& d = *hPCD;
            d.rc = rc; d.rc2 = rc * rc; d.inv_rc = 1 / rc; d.inv_rc2 = 1 / (rc * rc); d.k_coul = 138.93545764438198;
            std::vector<double> g2;
            if (p.reactionField) { const double er = p.rfDielectric, krf = (er - 1) / ((2 * er + 1) * rc * rc * rc), crf = 1 / rc + krf * rc * rc; g2.assign(NPGD, 0.0); g2[0] = rc * crf; g2[1] = -krf * rc * rc * rc; }
            else { Prolate S2(p.c, 64, NPGD - 1); g2 = S2.pg(); }
            for (int j = 0; j < NPGD; j++) { d.pg[j] = g2[j]; d.dpgs[j] = j + 1 < NPGD ? (j + 1) * g2[j + 1] * 2 / (rc * rc * rc) : 0; }
            d.swOn = pc.swOn; d.rsw = p.switchDist; d.invSw = pc.swOn ? 1 / (rc - p.switchDist) : 0;
            d.meshOn = pc.meshOn; d.excPBC = pc.excPBC;
            if (p.ljpme) {
                const auto a6 = fitP6(p.ljBeta, rc, NP6D); double p1 = 0; for (int j = NP6D - 1; j >= 0; j--) p1 += a6[j];
                d.ljpme = 1; d.inv_rc6 = p.ljShiftAtBeta ? p1 : std::pow(rc, -6);
                for (int j = 0; j < NP6D; j++) { d.p6[j] = a6[j]; d.dp6s[j] = j + 1 < NP6D ? -2 / (rc * rc) * (j + 1) * a6[j + 1] : 0; }
            }
        }

        std::vector<float2> hlj(n);
        // (sigma/2, sqrt(24 eps)): a pair's sigma is the sum, its 24 eps the product - the pair kernel's LJ prefactor directly
        for (int i = 0; i < n; i++) hlj[i] = make_float2(0.5 * hs.sig[i], std::sqrt(24 * hs.eps[i]));
        std::vector<float4> heprm(nexc);
        for (int e = 0; e < nexc; e++) heprm[e] = make_float4(hs.eqq[e], hs.esig[e], hs.eeps[e], 0);
        std::vector<int> exS(n + 1, 0), exL(2 * (size_t)nexc);
        for (int e = 0; e < nexc; e++) { exS[hs.ei[e] + 1]++; exS[hs.ej[e] + 1]++; }
        for (int i = 0; i < n; i++) exS[i + 1] += exS[i];
        { std::vector<int> fill(exS.begin(), exS.end() - 1);
          for (int e = 0; e < nexc; e++) { exL[fill[hs.ei[e]]++] = hs.ej[e]; exL[fill[hs.ej[e]]++] = hs.ei[e]; } }
        auto up = [this](auto*& d, const auto& v) { CK(dmalloc(&d, v.size() * sizeof(v[0]))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice)); };
        up(lj, hlj); up(eprm, heprm); up(ei, hs.ei); up(ej, hs.ej); up(exStart, exS); up(exList, exL);
        if (p.ljpme) { if (p.sorted || p.allPairs || p.internalBox) { omm::fail("omm: LJPME takes the periodic pair list"); } c6Totals(hs.sig, hs.eps); up(c6, hostC6); }
        if (p.allPairs) {   // a slot an atom, in system order, at its own position (no image): the exception kernel and the
                            // step's gather work unchanged; the pairs are allPairForces'
            maxSlots = n; T = (n + 31) / 32;
            std::vector<int> id(n); for (int i = 0; i < n; i++) id[i] = i;
            up(inv, id); up(slotAtom, id);
            CK(dmalloc(&img, n * sizeof(int4))); CK(cudaMemset(img, 0, n * sizeof(int4)));
            CK(dmalloc(&spos, n * sizeof(float4))); CK(dmalloc(&fslot, n * sizeof(float4))); CK(dmalloc(&energy, 8));
            for (int** q : {&ovf, &spov, &moved, &blown}) { CK(dmalloc(q, 4)); CK(cudaMemset(*q, 0, 4)); }
            allPairSetup(hs);
            CK(cudaMemset(fslot, 0, n * sizeof(float4)));
            if (p.dbl) { CK(dmalloc(&sposD, n * sizeof(double4))); CK(dmalloc(&fslotD, n * sizeof(double4))); CK(cudaMemset(fslotD, 0, n * sizeof(double4))); uploadD(0); }
            { int lo, hi; CK(cudaDeviceGetStreamPriorityRange(&lo, &hi)); CK(cudaStreamCreateWithPriority(&sMesh, cudaStreamNonBlocking, hi)); } CK(cudaStreamCreateWithFlags(&sExc, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&sOvf, cudaStreamNonBlocking));
            for (cudaEvent_t* e : {&evFork, &evMesh, &evExc, &evFlip, &evOvf}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
            chargeTotals(hs.q); CK(cudaDeviceSynchronize());
            return;
        }

        // the columns: p.colw wide - wider if a box is past the sort key's 65536 columns, narrower if its fullest column at
        // the start holds over half what a column's sort takes (COLMAX: a box ~100 nm tall at 0.45 nm)
        { double cw = p.colw;
          auto layoutOf = [&](double w) { ncx = std::max(1, (int)(box[0] / w)); ncy = std::max(1, (int)(box[1] / w)); colwx = box[0] / ncx; colwy = box[1] / ncy; ncols = ncx * ncy; };
          layoutOf(cw); while (ncols > 65536) { cw *= 1.05; layoutOf(cw); }
          for (int it = 0;; it++) {
              std::vector<std::vector<float>> cz; earlySlots(hs.pos, &cz); size_t most = 0; for (auto& v : cz) most = std::max(most, v.size());
              if (most <= COLMAX / 2) break;
              layoutOf(cw * 0.9);
              if (ncols > 65536 || it > 60) omm::fail("omm: the box is too tall for its columns (%zu atoms in one at %.3f nm wide, past %d; narrower ones would be past 65536)", most, cw, COLMAX / 2);
              cw *= 0.9;
          } }
        CK(dmalloc(&halfSkin, n * 4));
        setSkins(hs, p.skin, p.skinH);
        if (ncols > 65536) omm::fail("omm: %d columns, past the sort key's 16 bits", ncols);
        {   // the slots: every column padded to whole groups, and room for groups closed early at gaps (layoutColumns) - twice
            // what the starting positions need, and 8 groups more (the per-group grids are sized from it: n / 32 spare, or 64 groups, was 2-3 us
            // of DHFR's 100)
            std::vector<std::vector<float>> cz; const long early = earlySlots(hs.pos, &cz);
            maxSlots = n + (GS - 1) * ncols + (int)(2 * early) + 8 * GS; maxGroups = maxSlots / GS;
            if (p.sorted) {   // a column's cap: its fullest at the start, a quarter more and 32, in whole groups
                size_t most = 0; for (auto& v : cz) most = std::max(most, v.size());
                cap = ((int)(1.25 * most) + 32 + 31) / 32 * 32;
                if (cap > SCAPP) { omm::fail("omm: a column holds %zu atoms at the start; the sorted layout takes columns of at most %d (narrower columns: --col)", most, SCAPP * 4 / 5 - 32); }
                maxSlots = ncols * cap; maxGroups = maxSlots / GS;
                if (maxSlots >= (1 << 24)) { omm::fail("omm: the sorted layout takes at most 2^24 slots (%d)", maxSlots); }
            }
        }
        if (maxSlots >= (1 << 24)) { omm::fail("omm: %d slots, past a list entry's 24 bits (pairlist.cuh)", maxSlots); }
        CK(dmalloc(&idx, n * 4)); CK(dmalloc(&order, n * 4)); CK(dmalloc(&inv, n * 4));
        CK(dmalloc(&ckey, n * 4)); CK(dmalloc(&cskey, n * 4)); CK(dmalloc(&slotOff, n * 4));
        for (int** q : {&colCount, &colPad, &colStart, &colPadStart, &colPadEnd, &colCursor, &colPadStartN, &colPadEndN}) CK(dmalloc(q, ncols * 4));
        CK(dmalloc(&layGood, 8)); CK(cudaMemset(layGood, 0, 8));
        CK(dmalloc(&bkey, n * 4)); CK(dmalloc(&border, n * 4));
        CK(dmalloc(&exSlot, std::max<size_t>(1, exL.size()) * 4));
        CK(dmalloc(&exGroup, (size_t)maxSlots * EXG * sizeof(int2))); CK(dmalloc(&exBloom, (size_t)maxSlots * 8)); CK(cudaMemset(exBloom, 0, (size_t)maxSlots * 8));
        CK(dmalloc(&shalf, maxSlots * 4)); CK(dmalloc(&brec, maxSlots * sizeof(float4)));
        CK(dmalloc(&gcand, (size_t)(prm.sorted ? 1 : maxGroups) * GCAP * 4)); CK(dmalloc(&gnc, maxGroups * 4)); CK(dmalloc(&zbin, (size_t)ncols * NZB * 4));
        CK(dmalloc(&slotAtom, maxSlots * 4)); CK(dmalloc(&img, maxSlots * sizeof(int4)));
        CK(dmalloc(&spos, maxSlots * sizeof(float4))); CK(dmalloc(&slj, maxSlots * sizeof(float2))); CK(dmalloc(&fslot, maxSlots * sizeof(float4)));
        if (p.dbl) { CK(dmalloc(&sposD, maxSlots * sizeof(double4))); CK(dmalloc(&fslotD, maxSlots * sizeof(double4))); CK(cudaMemset(sposD, 0, maxSlots * sizeof(double4))); }
        if (p.ljpme) { CK(dmalloc(&sc6, maxSlots * sizeof(float))); CK(cudaMemset(sc6, 0, maxSlots * sizeof(float))); }
        CK(dmalloc(&gbox, maxGroups * sizeof(GBox)));
        CK(dmalloc(&llen, maxGroups * 4)); allocLists();
        CK(dmalloc(&govf, (2 * (size_t)maxGroups + 2) * 4)); CK(cudaMemset(govf, 0, (2 * (size_t)maxGroups + 2) * 4));
        CK(dmalloc(&ref, n * sizeof(float4))); CK(dmalloc(&sortRef, n * sizeof(float4))); CK(dmalloc(&driftBits, 4)); CK(cudaMemset(driftBits, 0, 4));
        CK(dmalloc(&maxHz, 4)); CK(dmalloc(&sortZ, maxGroups * sizeof(float)));
        for (int** q : {&ovf, &spov, &moved, &blown}) { CK(dmalloc(q, 4)); CK(cudaMemset(*q, 0, 4)); }
        CK(dmalloc(&energy, 8));
        if (p.sorted) {
            sorted = true;
            Rcol = (int)std::ceil(rc / std::min(colwx, colwy)) + 1;
            if (ncx < 2 * Rcol + 1 || ncy < 2 * Rcol + 1) { omm::fail("omm: the sorted layout needs at least %d columns a side (%d x %d)", 2 * Rcol + 1, ncx, ncy); }
            if (box[2] < 2 * rc + 1.0) { omm::fail("omm: the sorted layout needs the box at least 2 x cutoff + 1 nm tall"); }
            // the exclusion masks: bit d - 1 of exm[a] for the exception (a, a + d)
            std::vector<unsigned long long> hm(n, 0ull);
            for (int e = 0; e < nexc; e++) {
                const int a = std::min(hs.ei[e], hs.ej[e]), d = std::abs(hs.ei[e] - hs.ej[e]);
                if (d < 1 || d > 64) { omm::fail("omm: the sorted layout takes exceptions within 64 atoms in index; atoms %d and %d are %d apart", hs.ei[e], hs.ej[e], d); }
                hm[a] |= 1ull << (d - 1);
            }
            up(exm, hm);
            // the starting layout: each column's atoms by z, at the column's start
            std::vector<std::vector<std::pair<float, int>>> cz(ncols);
            for (int i = 0; i < n; i++) {
                double x[3]; for (int k = 0; k < 3; k++) { x[k] = hs.pos[3 * i + k] - box[k] * std::floor(hs.pos[3 * i + k] / box[k]); if (x[k] >= box[k]) x[k] = 0; }
                const int cx = std::min(ncx - 1, (int)(x[0] / colwx)), cy = std::min(ncy - 1, (int)(x[1] / colwy));
                cz[cx * ncy + cy].push_back({(float)x[2], i});
            }
            std::vector<int> hsa(maxSlots, -1), hn(ncols);
            for (int c = 0; c < ncols; c++) { std::sort(cz[c].begin(), cz[c].end()); hn[c] = cz[c].size(); for (int r = 0; r < hn[c]; r++) hsa[c * cap + r] = cz[c][r].second; }
            CK(cudaMemcpy(slotAtom, hsa.data(), maxSlots * 4, cudaMemcpyHostToDevice));
            up(colN, hn); CK(dmalloc(&slotAtomB, maxSlots * 4)); CK(dmalloc(&sexm, (size_t)maxSlots * 8));
            CK(dmalloc(&inbox, (size_t)ncols * SINB * 4)); CK(dmalloc(&inboxN, ncols * 4)); CK(cudaMemset(inboxN, 0, ncols * 4));
            CK(dmalloc(&szbin, (size_t)ncols * (SZB + 1) * 4));
        }
        { int lo, hi; CK(cudaDeviceGetStreamPriorityRange(&lo, &hi)); CK(cudaStreamCreateWithPriority(&sMesh, cudaStreamNonBlocking, hi)); } CK(cudaStreamCreateWithFlags(&sExc, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&sOvf, cudaStreamNonBlocking));
        for (cudaEvent_t* e : {&evFork, &evMesh, &evExc, &evFlip, &evOvf}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        size_t t1 = 0, t2 = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, t1, ckey, cskey, idx, order, n);
        cub::DeviceScan::ExclusiveSum(nullptr, t2, colCount, colStart, ncols);
        tmpb = std::max(t1, t2); CK(dmalloc(&tmp, tmpb));

        if (meshOn()) {
        // the mesh: along each axis, about c L_k / (pi rc) points (the same spacing whatever the box's shape); fixed from
        // here on - a box that changes (a barostat) rescales the spacing, setBox
        auto smooth = [](int v) { for (int q : {2, 3, 5, 7}) while (v % q == 0) v /= q; return v == 1; };
        for (int k = 0; k < 3; k++) {
            nm[k] = p.nf;
            // along the lattice vector's LENGTH, not the box's diagonal - the mesh's frequencies are a parallelepiped whose
            // inscribed sphere has radius pi n_k / |a_k| along each face (a triclinic box sized from its diagonal held too
            // few: DHFR in a dodecahedron, c 6.8 nm long and 4.8 high, was 8e-4 from PME at any tolerance) - and a
            // triclinic box's 1.2 times as many, measured: DHFR in OpenMM's dodecahedron and octahedron (relaxed) at
            // 9.2e-4 and 7.1e-4 Coulomb force error by length alone, 5.4e-4 / 4.8e-4 at 1.1, 3.4e-4 / 3.5e-4 at 1.2,
            // the rectangular box's 3.4e-4 (which 1.25 moves only to 3.1e-4: the rectangular box is not resolution-limited)
            const double len = k == 0 ? box[0] : k == 1 ? std::hypot(off[0], box[1]) : std::sqrt(off[1] * off[1] + off[2] * off[2] + box[2] * box[2]);
            if (nm[k] == 0) { nm[k] = (int)std::ceil((triclinic() ? 1.2 : 1.0) * p.c * len / (M_PI * rc)); while (!smooth(nm[k])) nm[k]++; }
        }
        ngrid = (size_t)nm[0] * nm[1] * nm[2];
        // (in double, the window and the split to degree 20: their transforms - the influence function's - from those)
        if (p.dbl) { winP = std::make_unique<Prolate>(p.c1, 64, NWIND - 1); splitP = std::make_unique<Prolate>(p.c, 64, NPGD - 1); }
        else { winP = std::make_unique<Prolate>(p.c1, 48, NWIN - 1); splitP = std::make_unique<Prolate>(p.c, 48, p.degree); }
        if (!p.dbl) {   // the window's polynomial and the point counts (the spacings: setBox)
            MeshConsts mc{}; mc.P = p.P;
            for (int k = 0; k < 3; k++) mc.n[k] = nm[k];
            for (int j = 0; j < NWIN; j++) { mc.win[j] = winP->a[j]; if (j) mc.dwin[j - 1] = j * winP->a[j]; }
            *hMC = mc;
        } else {
            MeshConstsD& mc = *hMCD; mc.P = p.P;
            for (int k = 0; k < 3; k++) mc.n[k] = nm[k];
            for (int j = 0; j < NWIND; j++) { mc.win[j] = winP->a[j]; mc.dwin[j] = j + 1 < NWIND ? (j + 1) * winP->a[j + 1] : 0; }
        }
        const int nh = nm[2] / 2 + 1; nspec = nm[0] * nm[1] * nh;
        {   // the split's transform at a wavenumber, chihat(k rc) = sum_i a_i cos(k rc x_i): its quadrature on the device
            std::vector<double> qa(splitP->gx.size()), qx(splitP->gx.size());
            for (size_t i = 0; i < qa.size(); i++) { qa[i] = splitP->gw[i] * splitP->psi(splitP->gx[i]) / splitP->mass; qx[i] = splitP->gx[i]; }
            nquad = (int)qa.size();
            CK(dmalloc(&dQuad, 2 * nquad * sizeof(double))); CK(cudaMemcpy(dQuad, qa.data(), nquad * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dQuad + nquad, qx.data(), nquad * 8, cudaMemcpyHostToDevice));
            CK(dmalloc(&dW1, (size_t)(nm[0] + nm[1] + nm[2]) * sizeof(double)));
        }
        chi0 = p.dbl ? splitP->chi(0) : S.chi(0); chargeTotals(hs.q);
        if (!p.dbl) {
        CK(dmalloc(&grid, ngrid * 4)); CK(dmalloc(&G, nspec * 4)); CK(dmalloc(&spec, nspec * sizeof(cufftComplex)));
        CK(dmalloc(&spill, (65536 + 1) * 4)); CK(cudaMemset(spill, 0, 4));
        if (p.ljpme) { CK(dmalloc(&grid6, ngrid * 4)); CK(dmalloc(&G6, nspec * 4)); CK(dmalloc(&spec6, nspec * sizeof(cufftComplex))); }
        KeepContext keep;
        if (cufftPlan3d(&fwd, nm[0], nm[1], nm[2], CUFFT_R2C) != CUFFT_SUCCESS || cufftPlan3d(&inv_, nm[0], nm[1], nm[2], CUFFT_C2R) != CUFFT_SUCCESS) { omm::fail("omm: cuFFT plan"); }
        } else {
        CK(dmalloc(&gridD, ngrid * 8)); CK(dmalloc(&GD, nspec * 8)); CK(dmalloc(&specD, nspec * sizeof(cufftDoubleComplex)));
        if (p.ljpme) { CK(dmalloc(&grid6D, ngrid * 8)); CK(dmalloc(&G6D, nspec * 8)); CK(dmalloc(&spec6D, nspec * sizeof(cufftDoubleComplex))); }
        KeepContext keep;
        if (cufftPlan3d(&fwd, nm[0], nm[1], nm[2], CUFFT_D2Z) != CUFFT_SUCCESS || cufftPlan3d(&inv_, nm[0], nm[1], nm[2], CUFFT_Z2D) != CUFFT_SUCCESS) { omm::fail("omm: cuFFT plan"); }
        }
        } else { chi0 = 0; chargeTotals(hs.q); }
        {
            int dev = 0, sms = 0, o1 = 0, o2 = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o1, buildLists<1>, BW * 32, 0)); CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o2, buildLists<2>, BW * 32, 0));
            const int full = (maxGroups + BW - 1) / BW;
            fetch = full > std::min(sms * o1, sms * o2);            // the counters only where the grid would not fit at once
            lb1 = fetch ? sms * o1 : full; lb2 = fetch ? sms * o2 : full;
            CK(dmalloc(&work, 8)); CK(cudaMemset(work, 0, 8));
            CK(dmalloc(&ovWork, 4)); CK(cudaMemset(ovWork, 0, 4)); ovBlocks = 4 * sms;
        }
        if (meshOn() && !p.dbl) {
        // the spread's tile: a group of SPREAD_CG x SPREAD_CG columns, their windows, and room for the atoms' drift
        ngc = ((ncx + SPREAD_CG - 1) / SPREAD_CG) * ((ncy + SPREAD_CG - 1) / SPREAD_CG);
        tileW = tileAcross(p.P);
        tileBytes = (size_t)tileW * tileW * (nm[2] | 1) * 4;
        // (a tile past the shared memory a block can have on this GPU - its opt-in limit less the kernel's static shared
        // memory: 99 KB on RTX 30/40 and A40/L4, 64 KB on RTX 20/T4, 163 KB on A100, 227 KB on H100 - a box tall in mesh
        // points: the spread without tiles, spreadDirect)
        int dev = 0, optin = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        size_t room = (size_t)optin;
        for (const void* k : {(const void*)spreadTile<5>, (const void*)spreadTile<6>}) {
            cudaFuncAttributes fa; CK(cudaFuncGetAttributes(&fa, k));
            room = std::min(room, (size_t)optin > fa.sharedSizeBytes ? (size_t)optin - fa.sharedSizeBytes : (size_t)0);
        }
        tileless = tileBytes > room;
        // (the kernels' limit is the process's, shared by every instance on the device: raised to the largest tile set,
        // never lowered under another instance's - a smaller box after a bigger one would fail the bigger one's launch)
        static size_t tileMax[64] = {}; size_t& tm = tileMax[dev & 63];
        if (!tileless) { tm = std::max(tm, tileBytes); for (const void* k : {(const void*)spreadTile<5>, (const void*)spreadTile<6>}) {
            CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)tm));
            CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));   // the most shared memory: blocks an SM
        } }
        }
        if (p.internalBox) allPairSetup(hs);
        { const DirectArgs da = directArgs(); CK(dmalloc(&dDirect, sizeof da)); CK(cudaMemcpy(dDirect, &da, sizeof da, cudaMemcpyHostToDevice)); }
        { const double o[3] = {off[0], off[1], off[2]}; setBox(box, 0, o); } CK(cudaDeviceSynchronize());
    }

    // the skins (heavy atoms, hydrogens): each atom's half skin and the searches' reach. Takes effect at the next rebuild;
    // a captured graph holds the reach, so capture again after a change.
    void setSkins(const HostSystem& hs, double skin, double skinH) {
        skin0 = skin; skinH0 = skinH;
        heavy.resize(n); for (int i = 0; i < n; i++) heavy[i] = hs.full && (hs.mass[i] >= 1.5 || hs.mass[i] == 0);   // (a massless site moves with its atoms)
        prm.skin = skin; prm.skinH = skinH;
        for (int k = 0; k < 3; k++) if (width(k) < 2 * (rc + std::max(skin, skinH))) { omm::fail("omm: the box is %.3f nm across along axis %d, under twice the cutoff and skin", width(k), k); }
        reach = rc + std::max(skin, skinH); hPC->reach = (float)reach;
        // a group's list room from the density: the atoms within reach of a group (its 8 atoms span ~0.36 nm) at the
        // system's mean density, with 35% for denser places (DHFR's lists peak near 1170 at 0.06 / 0.17 nm skins; a
        // TIP4P-Ew box, four sites a water, at 1567 - past the 1536 every system had once)
        const double rho = n / (box[0] * box[1] * box[2]), vol = 4.0 / 3 * M_PI * std::pow(reach + 0.36, 3);
        const int want = std::max(LCAP, ((int)std::ceil(1.35 * rho * vol) + 31) / 32 * 32);
        if (want != lcap) { lcap = want; CK(cudaDeviceSynchronize()); hPC->lcap = lcap; uploadPC(0); CK(cudaStreamSynchronize(0)); if (list) allocLists(); }
        // hydrogens (mass < 1.5, or every atom when the export has no masses) and the rest
        halfSkinH.resize(n);
        for (int i = 0; i < n; i++) halfSkinH[i] = (float)(0.5 * (heavy[i] ? skin : skinH));
        CK(cudaMemcpy(halfSkin, halfSkinH.data(), n * 4, cudaMemcpyHostToDevice)); uploadPC(0); CK(cudaStreamSynchronize(0));
    }
    // a new box's skins: those set (skin0, skinH0), cut to fit a box whose width leaves less than they need (the list's
    // reach under half the width; stock's bound is the cutoff alone) - a barostat squeezing a small box - with a tenth to
    // spare, and back up as it widens. The list must be rebuilt (a box change is). Past twice the cutoff, refused.
    double skin0 = 0, skinH0 = 0; std::vector<char> heavy;
    bool fitSkins(cudaStream_t st) {   // (true: the skins changed)
        double w = width(0); for (int k = 1; k < 3; k++) w = std::min(w, width(k));
        const double room = w / 2 - rc;
        if (room <= 0) omm::fail("omm: the box is %.3f nm across, under twice the %.3f nm cutoff", w, rc);
        const double s1 = std::min(skin0, 0.9 * room), s2 = std::min(skinH0, 0.9 * room);
        if (s1 == prm.skin && s2 == prm.skinH) return false;
        prm.skin = s1; prm.skinH = s2; reach = rc + std::max(s1, s2); hPC->reach = (float)reach;
        for (int i = 0; i < n; i++) halfSkinH[i] = (float)(0.5 * (heavy[i] ? s1 : s2));
        CK(cudaMemcpyAsync(halfSkin, halfSkinH.data(), n * 4, cudaMemcpyHostToDevice, st));
        return true;
    }
    // a new box (rectangular; the mesh's point counts and the columns' counts stay, their spacings follow): the constants,
    // the influence function (on the device: a 48-point quadrature a wavevector) and the background term. The lists and
    // slots are the old box's - rebuild before the next forces.
    // the spread tile's points across: SPREAD_CG columns' worth of mesh, a window and room for the drift. A column is
    // L / ncx and a mesh step L / nm, so the columns' share is CG nm / ncx whatever the box (and taken in integers: in
    // floats the same ratio, an exact integer, rounded up past itself on one side and not the other - a setup it refused
    // as "the box changed shape", and a barostat run it would have stopped)
    int tileAcross(int P) const { return std::max((SPREAD_CG * nm[0] + ncx - 1) / ncx, (SPREAD_CG * nm[1] + ncy - 1) / ncy) + P + 3; }
    // b: the diagonal (a_x, b_y, c_z); o: the off-diagonal (b_x, c_x, c_y), or none - rectangular
    // (deviceHas: the device's constants and influence function are this box's already - a barostat's moves inside a
    // graph, boxConstsFrom - and only the host's mirrors follow)
    void setBox(const double* b, cudaStream_t st = 0, const double* o = nullptr, bool deviceHas = false) {   // (on st: ordered after the work before it, no synchronisation)
        if (prm.allPairs) return;
        for (int k = 0; k < 3; k++) { box[k] = b[k]; off[k] = o ? o[k] : 0; }
        if (sorted && triclinic()) { omm::fail("omm: the sorted layout takes a rectangular box"); }
        bool refit = false;
        if (!heavy.empty()) { if (sharedConsts) CK(cudaStreamSynchronize(st)); refit = fitSkins(st); }   // (the reach uploaded with the box below)
        float L[3], invL[3]; for (int k = 0; k < 3; k++) { L[k] = (float)box[k]; invL[k] = (float)(1 / box[k]); }
        colwx = box[0] / ncx; colwy = box[1] / ncy;
        // (the mirror changes under work still queued that may read it - an upload a shared context's evaluation
        // captured: wait for it first. Alone, the upload below is the only reader)
        if (sharedConsts) CK(cudaStreamSynchronize(st));
        for (int k = 0; k < 3; k++) { hPC->L[k] = L[k]; hPC->invL[k] = invL[k]; }
        hPC->colw[0] = (float)colwx; hPC->colw[1] = (float)colwy;
        hPC->bx = (float)off[0]; hPC->cx = (float)off[1]; hPC->cy = (float)off[2]; hPC->tric = triclinic();
        hPC->m10 = (float)m10(); hPC->m20 = (float)m20(); hPC->m21 = (float)m21(); hPC->gfx = (float)(1 / width(0)); hPC->gfy = (float)(1 / width(1));
        if (prm.dbl) { for (int k = 0; k < 3; k++) { hPCD->L[k] = box[k]; hPCD->invL[k] = 1 / box[k]; } hPCD->bx = off[0]; hPCD->cx = off[1]; hPCD->cy = off[2]; }
        if (!deviceHas || refit) uploadPC(st);   // (the skins refit to a squeezed box: the device's reach is the old one)
        if (!meshOn()) { eBg = 0; if (prm.dbl && !deviceHas) uploadD(st); return; }
        double hk[3];
        MeshConsts& mc = *hMC;
        for (int k = 0; k < 3; k++) { hk[k] = box[k] / nm[k]; mc.h[k] = 1; mc.inv_h[k] = 1; mc.two_over_Ph[k] = 2.0 / prm.P; }   // (mesh units)
        mc.tm[0] = nm[0] / box[0]; mc.tm[1] = nm[0] * m10(); mc.tm[2] = nm[1] / box[1]; mc.tm[3] = nm[0] * m20(); mc.tm[4] = nm[1] * m21(); mc.tm[5] = nm[2] / box[2];
        if (!deviceHas) CK(cudaMemcpyToSymbolAsync(MC, hMC, sizeof(MeshConsts), 0, cudaMemcpyHostToDevice, st));
        if (prm.dbl) { for (int k = 0; k < 6; k++) hMCD->tm[k] = 0; hMCD->tm[0] = nm[0] / box[0]; hMCD->tm[1] = nm[0] * m10(); hMCD->tm[2] = nm[1] / box[1]; hMCD->tm[3] = nm[0] * m20(); hMCD->tm[4] = nm[1] * m21(); hMCD->tm[5] = nm[2] / box[2]; }
        const int tw = tileAcross(prm.P);
        if (!prm.dbl && tw > tileW) tileless = true;   // (the box reshaped past the tile set up for it: no tiles from here)
        // (the window's transform at each mesh frequency: its argument 2 pi |f| / L * P h / 2 = pi P |f| / n has no box in it,
        // so it is evaluated once and only the factor P h / 2 follows the box - a barostat's move, ~190 us of host before)
        if (chiW.empty()) for (int k = 0; k < 3; k++) for (int m = 0; m < nm[k]; m++) { const int f = m <= nm[k] / 2 ? m : m - nm[k]; chiW.push_back(winP->mass * winP->chihat(M_PI * prm.P * std::abs(f) / nm[k])); }
        std::vector<double> w1; w1.reserve(chiW.size());
        for (int k = 0, q = 0; k < 3; k++) for (int m = 0; m < nm[k]; m++) w1.push_back((prm.P / 2.0) * chiW[q++]);
        hostW1 = w1; CK(cudaMemcpyAsync(dW1, hostW1.data(), hostW1.size() * 8, cudaMemcpyHostToDevice, st));
        const double V = box[0] * box[1] * box[2];
        eBg = -138.93545764438198 * qsum * qsum / (2 * V) * 2 * M_PI * rc * rc * splitP->x2();
        if (deviceHas) return;
        if (!prm.dbl) {
        influence<<<(unsigned)(((size_t)nspec * INFL + 255) / 256), 256, 0, st>>>(nm[0], nm[1], nm[2], 1 / box[0], m10(), 1 / box[1], m20(), m21(), 1 / box[2], rc, 1 / V, dQuad, nquad, dW1, G);
        if (prm.ljpme) influence6<<<(nspec + 255) / 256, 256, 0, st>>>(nm[0], nm[1], nm[2], 1 / box[0], m10(), 1 / box[1], m20(), m21(), 1 / box[2], prm.ljBeta, 1 / V, dW1, G6);
        } else {
        influence<<<(unsigned)(((size_t)nspec * INFL + 255) / 256), 256, 0, st>>>(nm[0], nm[1], nm[2], 1 / box[0], m10(), 1 / box[1], m20(), m21(), 1 / box[2], rc, 1 / V, dQuad, nquad, dW1, GD);
        if (prm.ljpme) influence6<<<(nspec + 255) / 256, 256, 0, st>>>(nm[0], nm[1], nm[2], 1 / box[0], m10(), 1 / box[1], m20(), m21(), 1 / box[2], prm.ljBeta, 1 / V, dW1, G6D);
        uploadD(st);
        }
        CK(cudaGetLastError());
        eBg = -138.93545764438198 * qsum * qsum / (2 * V) * 2 * M_PI * rc * rc * splitP->x2();
    }
    // the box as a device array has it (B: boxTransform's six), inside a graph: the constants, and the influence function
    // (the host's mirrors are the capture's until setBox is called with the same box, after the graph)
    void boxConstsFrom(const double* B, cudaStream_t st) {
        void *pc, *pcd, *mc, *mcd; CK(cudaGetSymbolAddress(&pc, PC)); CK(cudaGetSymbolAddress(&pcd, PCD)); CK(cudaGetSymbolAddress(&mc, MC)); CK(cudaGetSymbolAddress(&mcd, MCD));
        boxConsts<<<1, 1, 0, st>>>(B, (PairConsts*)pc, prm.dbl ? (PairConstsD*)pcd : nullptr, meshOn() ? (MeshConsts*)mc : nullptr, meshOn() && prm.dbl ? (MeshConstsD*)mcd : nullptr, ncx, ncy, nm[0], nm[1], nm[2]);
    }
    void influenceFrom(const double* B, cudaStream_t st) {
        if (!meshOn()) return;
        if (!prm.dbl) {
            influence<<<(unsigned)(((size_t)nspec * INFL + 255) / 256), 256, 0, st>>>(nm[0], nm[1], nm[2], 0, 0, 0, 0, 0, 0, rc, 0, dQuad, nquad, dW1, G, B);
            if (prm.ljpme) influence6<<<(nspec + 255) / 256, 256, 0, st>>>(nm[0], nm[1], nm[2], 0, 0, 0, 0, 0, 0, prm.ljBeta, 0, dW1, G6, B);
        } else {
            influence<<<(unsigned)(((size_t)nspec * INFL + 255) / 256), 256, 0, st>>>(nm[0], nm[1], nm[2], 0, 0, 0, 0, 0, 0, rc, 0, dQuad, nquad, dW1, GD, B);
            if (prm.ljpme) influence6<<<(nspec + 255) / 256, 256, 0, st>>>(nm[0], nm[1], nm[2], 0, 0, 0, 0, 0, 0, prm.ljBeta, 0, dW1, G6D, B);
        }
    }
    // what follows the charges: their sum (the neutralising background's energy, setBox) and the self energy
    void chargeTotals(const std::vector<double>& q) {
        double qs = 0, q2 = 0; for (double v : q) { qs += v; q2 += v * v; }
        qsum = qs; eSelf = meshOn() ? -138.93545764438198 * chi0 / rc * q2 : 0;
    }
    // new parameters for the same atoms and exceptions (a NonbondedForce's offsets at new global values, or its parameters
    // updated in a context): the LJ and exception parameters on st, and into the slots now (a captured graph's next
    // replay reads them: nothing has to be rebuilt), the charge totals; the charges themselves are the caller's (posq's w)
    void setParameters(const std::vector<double>& q, const std::vector<double>& sig, const std::vector<double>& eps,
                       const std::vector<double>& eqq, const std::vector<double>& esig, const std::vector<double>& eeps, cudaStream_t st) {
        hostLJ.resize(n); hostE.resize(nexc);
        for (int i = 0; i < n; i++) hostLJ[i] = make_float2(0.5 * sig[i], std::sqrt(24 * eps[i]));
        for (int e = 0; e < nexc; e++) hostE[e] = make_float4(eqq[e], esig[e], eeps[e], 0);
        CK(cudaMemcpyAsync(lj, hostLJ.data(), n * sizeof(float2), cudaMemcpyHostToDevice, st));
        if (nexc) CK(cudaMemcpyAsync(eprm, hostE.data(), nexc * sizeof(float4), cudaMemcpyHostToDevice, st));
        if (!sorted && listBuilt) slotLJ<<<(n + 255) / 256, 256, 0, st>>>(n, inv, lj, slj);   // (the sorted layout copies them every step)
        if (prm.ljpme) {
            c6Totals(sig, eps); CK(cudaMemcpyAsync(c6, hostC6.data(), n * 4, cudaMemcpyHostToDevice, st));
            if (listBuilt) slotC6<<<(n + 255) / 256, 256, 0, st>>>(n, inv, c6, sc6);
        }
        CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());   // (from host buffers the next call refills)
        chargeTotals(q);
        eBg = meshOn() ? -138.93545764438198 * qsum * qsum / (2 * box[0] * box[1] * box[2]) * 2 * M_PI * rc * rc * splitP->x2() : 0;
    }
    std::vector<float2> hostLJ; std::vector<float4> hostE;
    bool listBuilt = false;
    void rebuild(const float4* posq, cudaStream_t st) {
        if (sorted) { sortStep(posq, st); return; }
        listsStale = false;
        if (prm.allPairs) return;
        listBuilt = true;
        // (the layout into scratch, taken only if it fits: layoutCommit)
        CK(cudaMemsetAsync(colCount, 0, ncols * 4, st)); CK(cudaMemsetAsync(layGood, 0x01, 4, st)); CK(cudaMemsetAsync(layGood + 1, 0, 4, st));
        columnKeys<<<(n + 255) / 256, 256, 0, st>>>(n, posq, ncx, ncy, colwx, colwy, ckey, idx, colCount);
        size_t tb = tmpb; cub::DeviceScan::ExclusiveSum(tmp, tb, colCount, colStart, ncols, st);
        CK(cudaMemsetAsync(colCursor, 0, ncols * 4, st));
        scatterByColumn<<<(n + 255) / 256, 256, 0, st>>>(n, ckey, colStart, colCursor, bkey, border);
        sortColumns<<<ncols, 256, 0, st>>>(colStart, colCount, bkey, border, cskey, order, ovf, layGood);
        layoutColumns<<<(ncols + 127) / 128, 128, 0, st>>>(ncols, colStart, colCount, cskey, (float)(box[2] / 65536.0), colPad, slotOff);
        tb = tmpb; cub::DeviceScan::ExclusiveSum(tmp, tb, colPad, colPadStartN, ncols, st);
        columnEnds<<<(ncols + 255) / 256, 256, 0, st>>>(ncols, colPadStartN, colPad, colPadEndN, maxSlots, ovf, layGood);
        layoutCommit<<<(std::max(maxSlots, ncols) + 255) / 256, 256, 0, st>>>(ncols, maxSlots, layGood, colPadStartN, colPadEndN, colPadStart, colPadEnd, slotAtom, spos, slj, sc6, maxHz, driftBits, work);
        placeSlots<<<(n + 255) / 256, 256, 0, st>>>(n, cskey, order, slotOff, colPadStart, maxSlots, posq, lj, spos, slj, inv, slotAtom, layGood);
        slotHalfSkin<<<(n + 255) / 256, 256, 0, st>>>(n, inv, halfSkin, shalf, layGood);
        if (prm.ljpme) slotC6<<<(n + 255) / 256, 256, 0, st>>>(n, inv, c6, sc6, layGood);
        recordImages<<<(maxSlots + 255) / 256, 256, 0, st>>>(maxSlots, slotAtom, posq, img, ref, layGood, halfSkin);
        groupBoxes<<<(maxGroups + 127) / 128, 128, 0, st>>>(maxGroups, spos, slotAtom, shalf, brec, gbox, layGood, maxHz, sortZ, govf);
        columnZBins<<<(ncols * NZB + 255) / 256, 256, 0, st>>>(ncols, colPadStart, colPadEnd, sortZ, zbin, layGood);
        recordRef<<<(n + 255) / 256, 256, 0, st>>>(n, posq, sortRef, layGood, nullptr);
        slotExclusions<<<(n + 255) / 256, 256, 0, st>>>(n, exStart, exList, inv, exSlot, exGroup, exBloom, ovf, layGood);
        buildLists<1><<<lb1, BW * 32, 0, st>>>(gcand, gnc, maxGroups, ncx, ncy, colwx, colwy, reach, (float)rc, shalf, driftBits, maxHz, sortZ, zbin, gbox, colPadStart, colPadEnd, spos, brec, slotAtom, inv,
                                                                 exStart, exSlot, exGroup, exBloom, list, lexcl, llen, ovf, true, layGood, nullptr, fetch ? work : nullptr, govf);
        buildLists<2><<<lb2, BW * 32, 0, st>>>(gcand, gnc, maxGroups, ncx, ncy, colwx, colwy, reach, (float)rc, shalf, driftBits, maxHz, sortZ, zbin, gbox, colPadStart, colPadEnd, spos, brec, slotAtom, inv,
                                                                 exStart, exSlot, exGroup, exBloom, list, lexcl, llen, ovf, true, layGood, nullptr, fetch ? work + 1 : nullptr, govf);
    }
    // a light rebuild: the slots stay, the group boxes and lists are rebuilt from where the atoms are now (spos must be
    // current: after gather). `when`: a device flag - each kernel returns at once unless it is set (a graph conditional
    // node cost ~11 us a step on an A100 whether it ran its body or not; three early exits cost a few)
    void relist(const float4* posq, cudaStream_t st, const int* when, unsigned long long* counter) {
        if (sorted || prm.allPairs) return;
        recordRef<<<(n + 255) / 256, 256, 0, st>>>(n, posq, ref, when, maxHz, halfSkin);
        groupBoxes<<<(maxGroups + 127) / 128, 128, 0, st>>>(maxGroups, spos, slotAtom, shalf, brec, gbox, when, maxHz, nullptr, govf);
        buildLists<1><<<lb1, BW * 32, 0, st>>>(gcand, gnc, maxGroups, ncx, ncy, colwx, colwy, reach, (float)rc, shalf, driftBits, maxHz, sortZ, zbin, gbox, colPadStart, colPadEnd, spos, brec, slotAtom, inv,
                                                                 exStart, exSlot, exGroup, exBloom, list, lexcl, llen, ovf, true, when, counter, fetch ? work : nullptr, govf);
        buildLists<2><<<lb2, BW * 32, 0, st>>>(gcand, gnc, maxGroups, ncx, ncy, colwx, colwy, reach, (float)rc, shalf, driftBits, maxHz, sortZ, zbin, gbox, colPadStart, colPadEnd, spos, brec, slotAtom, inv,
                                                                 exStart, exSlot, exGroup, exBloom, list, lexcl, llen, ovf, true, when, counter, fetch ? work + 1 : nullptr, govf);
    }
    void gather(const float4* posq, cudaStream_t st, float4* fsys = nullptr, int nsys = 0) {
        int m = std::max(std::max(maxSlots, nsys), (int)ngrid);
        if (sorted) { if (fsys) gatherSlots<<<(nsys + 255) / 256, 256, 0, st>>>(0, slotAtom, img, posq, spos, nullptr, nsys, fsys, 0, nullptr, StepStart{}); return; }   // (sortStep wrote the slots)
        gatherSlots<<<(m + 255) / 256, 256, 0, st>>>(maxSlots, slotAtom, img, posq, spos, nullptr, nsys, fsys, 0, nullptr, StepStart{});
    }
    // the step's start in one kernel: slot positions, slot forces and mesh zeroed, fsys (system order) zeroed
    void gatherAndClear(const float4* posq, float4* fsys, int nsys, cudaStream_t st, StepStart ss = StepStart{}) {
        int m = std::max(std::max(maxSlots, nsys), (int)ngrid);
        ss.work = work;
        if (sorted) {   // the step's bookkeeping, fsys and the mesh zeroed; then the sort (its slots, their forces zeroed)
            gatherSlots<<<(std::max(nsys, (int)ngrid) + 255) / 256, 256, 0, st>>>(0, slotAtom, img, posq, spos, nullptr, nsys, fsys, (int)ngrid, grid, ss);
            sortStep(posq, st); return;
        }
        gatherSlots<<<(m + 255) / 256, 256, 0, st>>>(maxSlots, slotAtom, img, posq, spos, fslot, nsys, fsys, (int)ngrid, grid, ss);
        if (prm.dbl) gatherD<<<(maxSlots + 255) / 256, 256, 0, st>>>(maxSlots, slotAtom, img, sysPosD, sposD, fslotD);
    }
    void checkDisplacement(const float4* posq, cudaStream_t st) {
        float lim = 0.5f * prm.skin;
        displacementCheck<<<(n + 255) / 256, 256, 0, st>>>(n, posq, ref, lim * lim, moved);
    }
    // slot-order forces (fslot, zeroed here) and, with energy, the energy into this->energy (zeroed here; the constant
    // self and background terms are eSelf + eBg, on the host). Three branches run at once - the pair kernel on st, the
    // mesh and the exceptions each on a stream of their own - and join on st; all three add into fslot atomically.
    // the exceptions a force evaluation takes: all of them, or the first nexcNow (a caller that ordered them so)
    int nexcNow = -1;
    int excNow() const { return nexcNow >= 0 ? nexcNow : nexc; }
    // parts: 1 the direct space (the pairs, the overflow atoms, the exceptions - and with them the excluded pairs' mesh
    // corrections), 2 the mesh; both by default (OpenMM's reciprocal-space force group asks for one at a time)
    void forces(bool withEnergy, cudaStream_t st, bool cleared = false, int parts = 3) {
        if (prm.dbl) { forcesD(withEnergy, st, cleared, parts); return; }
        const bool direct = parts & 1, mesh = (parts & 2) && meshOn();
        if (!cleared) CK(cudaMemsetAsync(fslot, 0, maxSlots * sizeof(float4), st));
        if (withEnergy) CK(cudaMemsetAsync(energy, 0, 8, st));
        const bool first = relistFirst && direct && beforePairs;
        if (first) beforePairs(st);
        CK(cudaEventRecord(evFork, st));
        CK(cudaStreamWaitEvent(sMesh, evFork, 0)); CK(cudaStreamWaitEvent(sExc, evFork, 0));
        // the mesh
        if (mesh) {
        if (!cleared) CK(cudaMemsetAsync(grid, 0, (size_t)ngrid * 4, sMesh));
        spread(grid, nullptr);
        cufftSetStream(fwd, sMesh); cufftSetStream(inv_, sMesh);
        cufftExecR2C(fwd, grid, spec);
        if (withEnergy) applyInfluence<true><<<(nspec + 255) / 256, 256, 0, sMesh>>>(nspec, G, spec, energy);
        else applyInfluence<false><<<(nspec + 255) / 256, 256, 0, sMesh>>>(nspec, G, spec, energy);
        cufftExecC2R(inv_, spec, grid);
        if (prm.P == 5) interpolateForces<5><<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, spos, slotAtom, grid, fslot);
        else interpolateForces<6><<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, spos, slotAtom, grid, fslot);
        if (prm.ljpme) {   // (the dispersion's mesh, weights c: the same window and plans)
            CK(cudaMemsetAsync(grid6, 0, (size_t)ngrid * 4, sMesh));
            spread(grid6, sc6);
            cufftExecR2C(fwd, grid6, spec6);
            if (withEnergy) applyInfluence<true><<<(nspec + 255) / 256, 256, 0, sMesh>>>(nspec, G6, spec6, energy);
            else applyInfluence<false><<<(nspec + 255) / 256, 256, 0, sMesh>>>(nspec, G6, spec6, energy);
            cufftExecC2R(inv_, spec6, grid6);
            if (prm.P == 5) interpolateForces<5><<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, spos, slotAtom, grid6, fslot, sc6);
            else interpolateForces<6><<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, spos, slotAtom, grid6, fslot, sc6);
        }
        }
        CK(cudaEventRecord(evMesh, sMesh));
        // the exceptions, and whatever the caller hangs on that stream (extra)
        if (exceptionsHere && direct && excNow() > 0) exceptionForces<<<(excNow() + 255) / 256, 256, 0, sExc>>>(excNow(), ei, ej, eprm, inv, spos, img, fslot, withEnergy ? energy : nullptr, sc6, (float)prm.ljBeta);
        if (extra) extra(sExc);
        CK(cudaEventRecord(evExc, sExc));
        // the pairs (and, without them, no relist: the next evaluation that takes them finds the same atoms past their
        // half skins, against the same references)
        if (direct) {
        if (beforePairs && !first) beforePairs(st);
        if (overflow) {
            flipOverflow<<<(ovCap + 127) / 128, 128, 0, st>>>(overflow, ovCap, inv, slj, ovWork);
            CK(cudaEventRecord(evFlip, st)); CK(cudaStreamWaitEvent(sOvf, evFlip, 0));
            overflowForces<<<std::min((ovCap * 32 + 127) / 128, ovBlocks), 128, 0, sOvf>>>(overflow, ovCap, directArgs(), inv, fslot, fallback, ovWork, ljTab, ljCls, ljNc);
            CK(cudaEventRecord(evOvf, sOvf));
        }
        if (besidePairs) besidePairs(st, withEnergy);
        pairs(withEnergy, st);
        if (afterPairs) afterPairs(st, withEnergy);
        if (overflow) { CK(cudaStreamWaitEvent(st, evOvf, 0)); flipOverflow<<<(ovCap + 127) / 128, 128, 0, st>>>(overflow, ovCap, inv, slj); }
        }
        CK(cudaStreamWaitEvent(st, evMesh, 0)); CK(cudaStreamWaitEvent(st, evExc, 0));
    }
    // a mesh's spread on sMesh (wt: each slot's weight, in place of its charge): the tiles, then any past their room
    int* spill = nullptr;
    void spread(float* g, const float* wt) {
        if (tileless) {
            if (prm.P == 5) spreadDirect<5><<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, spos, slotAtom, g, wt);
            else spreadDirect<6><<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, spos, slotAtom, g, wt);
            return;
        }
        if (prm.P == 5) { spreadTile<5><<<ngc, 256, tileBytes, sMesh>>>(ncx, ncy, SPREAD_CG, tileW, colPadStart, colPadEnd, spos, slotAtom, g, spov, wt, spill);
                          spreadSpill<5><<<1, 256, 0, sMesh>>>(ncx, ncy, SPREAD_CG, colPadStart, colPadEnd, spos, slotAtom, g, wt, spill); }
        else { spreadTile<6><<<ngc, 256, tileBytes, sMesh>>>(ncx, ncy, SPREAD_CG, tileW, colPadStart, colPadEnd, spos, slotAtom, g, spov, wt, spill);
               spreadSpill<6><<<1, 256, 0, sMesh>>>(ncx, ncy, SPREAD_CG, colPadStart, colPadEnd, spos, slotAtom, g, wt, spill); }
    }
    // double precision's evaluation: forces() with the double kernels (the same streams, the same joins)
    template <int P> void meshD(double* g, double* G_, cufftDoubleComplex* sp, const float* wt, bool withEnergy) {
        CK(cudaMemsetAsync(g, 0, ngrid * 8, sMesh));
        spreadD<P><<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, sposD, slotAtom, g, wt);
        cufftExecD2Z(fwd, g, sp);
        if (withEnergy) applyInfluenceD<true><<<(nspec + 255) / 256, 256, 0, sMesh>>>(nspec, G_, sp, energy);
        else applyInfluenceD<false><<<(nspec + 255) / 256, 256, 0, sMesh>>>(nspec, G_, sp, energy);
        cufftExecZ2D(inv_, sp, g);
        interpolateD<P><<<(maxSlots + 127) / 128, 128, 0, sMesh>>>(maxSlots, sposD, slotAtom, g, fslotD, wt);
    }
    void meshDP(double* g, double* G_, cufftDoubleComplex* sp, const float* wt, bool withEnergy) {
        switch (prm.P) { case 5: meshD<5>(g, G_, sp, wt, withEnergy); break; case 6: meshD<6>(g, G_, sp, wt, withEnergy); break;
                         case 8: meshD<8>(g, G_, sp, wt, withEnergy); break; case 10: meshD<10>(g, G_, sp, wt, withEnergy); break;
                         default: omm::fail("omm: double precision's window takes 5, 6, 8 or 10 points, not %d", prm.P); }
    }
    void forcesD(bool withEnergy, cudaStream_t st, bool cleared, int parts) {
        const bool direct = parts & 1, mesh = (parts & 2) && meshOn();
        if (!cleared) CK(cudaMemsetAsync(fslotD, 0, maxSlots * sizeof(double4), st));
        if (withEnergy) CK(cudaMemsetAsync(energy, 0, 8, st));
        CK(cudaEventRecord(evFork, st));
        CK(cudaStreamWaitEvent(sMesh, evFork, 0)); CK(cudaStreamWaitEvent(sExc, evFork, 0));
        if (mesh) {
            cufftSetStream(fwd, sMesh); cufftSetStream(inv_, sMesh);
            meshDP(gridD, GD, specD, nullptr, withEnergy);
            if (prm.ljpme) meshDP(grid6D, G6D, spec6D, sc6, withEnergy);
        }
        CK(cudaEventRecord(evMesh, sMesh));
        if (exceptionsHere && direct && excNow() > 0) exceptionForces<double><<<(excNow() + 255) / 256, 256, 0, sExc>>>(excNow(), ei, ej, eprm, inv, sposD, img, fslotD, withEnergy ? energy : nullptr, sc6, (float)prm.ljBeta);
        if (extra) extra(sExc);
        CK(cudaEventRecord(evExc, sExc));
        if (direct) {
            if (beforePairs) beforePairs(st);
            if (overflow) {
                flipOverflow<<<(ovCap + 127) / 128, 128, 0, st>>>(overflow, ovCap, inv, slj, ovWork);
                CK(cudaEventRecord(evFlip, st)); CK(cudaStreamWaitEvent(sOvf, evFlip, 0));
                overflowForces<double><<<std::min((ovCap * 32 + 127) / 128, ovBlocks), 128, 0, sOvf>>>(overflow, ovCap, directArgs(), inv, fslotD, fallback, ovWork);
                CK(cudaEventRecord(evOvf, sOvf));
            }
            if (besidePairs) besidePairs(st, withEnergy);
            const int gb = (maxGroups * 32 + 127) / 128;
            if (prm.allPairs) {
                AllPairArgs A{n, T, spos, lj, excIdx, excMask, nullptr, sposD, apRun};
                if (withEnergy) allPairForces<true, false, double><<<apGrid, 128, 0, st>>>(A, fslotD, energy);
                else allPairForces<false, false, double><<<apGrid, 128, 0, st>>>(A, fslotD, energy);
            } else if (prm.internalBox) {
                AllPairArgs A{n, T, sysPos, lj, excIdx, excMask, inv, sysPosD, apRun};
                if (withEnergy) groupForcesT<true, true, false, double><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, sposD, slj, slotAtom, fslotD, energy, fallback, A, nullptr, govf, dDirect);
                else groupForcesT<false, true, false, double><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, sposD, slj, slotAtom, fslotD, energy, fallback, A, nullptr, govf, dDirect);
            } else if (prm.ljpme) {
                if (withEnergy) groupForcesT<true, false, true, double><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, sposD, slj, slotAtom, fslotD, energy, nullptr, AllPairArgs{}, sc6, govf, dDirect);
                else groupForcesT<false, false, true, double><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, sposD, slj, slotAtom, fslotD, energy, nullptr, AllPairArgs{}, sc6, govf, dDirect);
            } else {
                if (withEnergy) groupForcesT<true, false, false, double><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, sposD, slj, slotAtom, fslotD, energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect);
                else groupForcesT<false, false, false, double><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, sposD, slj, slotAtom, fslotD, energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect);
            }
            if (afterPairs) afterPairs(st, withEnergy);
            if (overflow) { CK(cudaStreamWaitEvent(st, evOvf, 0)); flipOverflow<<<(ovCap + 127) / 128, 128, 0, st>>>(overflow, ovCap, inv, slj); }
        }
        CK(cudaStreamWaitEvent(st, evMesh, 0)); CK(cudaStreamWaitEvent(st, evExc, 0));
    }
    // all pairs, the short way (a small system's every microsecond is a launch): the exceptions and the pairs on one
    // stream, from the caller's system-order positions (posq; posqD in double) - no slots to gather into; the forces into
    // fslot (fslotD), which the caller reads and zeroes (ommOut)
    // fo: the forces straight into a caller's fixed-point buffer (OpenMM's) rather than the slots
    void forcesAllPairs(bool withEnergy, cudaStream_t st, const float4* posq, const double4* posqD, FixedOut fo = FixedOut{}, const float* qSep = nullptr) {
        if (withEnergy) CK(cudaMemsetAsync(energy, 0, 8, st));
        double* en = withEnergy ? energy : nullptr;
        // (the exceptions beside the pairs, on a stream of their own: in series they added their 6.5 us to the pairs')
        if (nexc) { CK(cudaEventRecord(evFork, st)); CK(cudaStreamWaitEvent(sExc, evFork, 0)); }
        if (!prm.dbl) {
            if (nexc) exceptionForces<float><<<(nexc + 255) / 256, 256, 0, sExc>>>(nexc, ei, ej, eprm, inv, posq, img, fslot, en, nullptr, 0.f, fo);
            const AllPairArgs A{n, T, posq, lj, excIdx, excMask, nullptr, nullptr, apRun, fo, qSep};
            if (qSep) {
                if (prm.allPairsCut) { if (withEnergy) allPairForces<true, true, float, true><<<apGrid, 128, 0, st>>>(A, fslot, energy); else allPairForces<false, true, float, true><<<apGrid, 128, 0, st>>>(A, fslot, energy); }
                else { if (withEnergy) allPairForces<true, false, float, true><<<apGrid, 128, 0, st>>>(A, fslot, energy); else allPairForces<false, false, float, true><<<apGrid, 128, 0, st>>>(A, fslot, energy); }
            } else if (prm.allPairsCut) { if (withEnergy) allPairForces<true, true><<<apGrid, 128, 0, st>>>(A, fslot, energy); else allPairForces<false, true><<<apGrid, 128, 0, st>>>(A, fslot, energy); }
            else { if (withEnergy) allPairForces<true, false><<<apGrid, 128, 0, st>>>(A, fslot, energy); else allPairForces<false, false><<<apGrid, 128, 0, st>>>(A, fslot, energy); }
        } else {
            if (nexc) exceptionForces<double><<<(nexc + 255) / 256, 256, 0, sExc>>>(nexc, ei, ej, eprm, inv, posqD, img, fslotD, en, nullptr, 0.f, fo);
            const AllPairArgs A{n, T, posq, lj, excIdx, excMask, nullptr, posqD, apRun, fo};
            if (prm.allPairsCut) { if (withEnergy) allPairForces<true, true, double><<<apGrid, 128, 0, st>>>(A, fslotD, energy); else allPairForces<false, true, double><<<apGrid, 128, 0, st>>>(A, fslotD, energy); }
            else { if (withEnergy) allPairForces<true, false, double><<<apGrid, 128, 0, st>>>(A, fslotD, energy); else allPairForces<false, false, double><<<apGrid, 128, 0, st>>>(A, fslotD, energy); }
        }
        if (nexc) { CK(cudaEventRecord(evExc, sExc)); CK(cudaStreamWaitEvent(st, evExc, 0)); }
    }
    void pairs(bool withEnergy, cudaStream_t st) {
        if (prm.allPairs) {
            const AllPairArgs A{n, T, spos, lj, excIdx, excMask, nullptr, nullptr, apRun};
            if (withEnergy) allPairForces<true, false><<<apGrid, 128, 0, st>>>(A, fslot, energy);
            else allPairForces<false, false><<<apGrid, 128, 0, st>>>(A, fslot, energy);
            return;
        }
        if (prm.internalBox) {   // (the list's kernel, or - the caller's flag set - every pair within the cutoff instead)
            const AllPairArgs A{n, T, sysPos, lj, excIdx, excMask, inv, nullptr, apRun};
            if (withEnergy) groupForcesT<true, true><<<(maxGroups * 32 + 127) / 128, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, spos, slj, slotAtom, fslot, energy, fallback, A, nullptr, govf, dDirect);
            else groupForcesT<false, true><<<(maxGroups * 32 + 127) / 128, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, spos, slj, slotAtom, fslot, energy, fallback, A, nullptr, govf, dDirect);
            return;
        }
        if (sorted) {
            const int warps = ncols * (cap / GS), blocks = (warps * 32 + 127) / 128;
            if (withEnergy) columnPairs<true><<<blocks, 128, 0, st>>>(ncx, ncy, cap, Rcol, colN, szbin, spos, slj, slotAtom, sexm, fslot, energy);
            else columnPairs<false><<<blocks, 128, 0, st>>>(ncx, ncy, cap, Rcol, colN, szbin, spos, slj, slotAtom, sexm, fslot, energy);
            return;
        }
        const int gb = (maxGroups * 32 + 127) / 128;
        if (ljTab && !prm.ljpme) {
            if (withEnergy) groupForcesT<true, false, false, float, true><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, spos, slj, slotAtom, fslot, energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect, ljTab, ljCls, ljNc);
            else groupForcesT<false, false, false, float, true><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, spos, slj, slotAtom, fslot, energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect, ljTab, ljCls, ljNc);
            return;
        }
        if (prm.ljpme) {
            if (withEnergy) groupForcesT<true, false, true><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, spos, slj, slotAtom, fslot, energy, nullptr, AllPairArgs{}, sc6, govf, dDirect);
            else groupForcesT<false, false, true><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, spos, slj, slotAtom, fslot, energy, nullptr, AllPairArgs{}, sc6, govf, dDirect);
            return;
        }
        if (ownPairs && ownPairs(st, withEnergy)) return;
        if (withEnergy) groupForcesT<true><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, spos, slj, slotAtom, fslot, energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect);
        else groupForcesT<false><<<gb, 128, 0, st>>>(maxGroups, 1, lcap, list, lexcl, llen, spos, slj, slotAtom, fslot, energy, nullptr, AllPairArgs{}, nullptr, govf, dDirect);
    }
    void addForces(float4* f, cudaStream_t st) {
        addSlotForces<<<(maxSlots + 255) / 256, 256, 0, st>>>(maxSlots, slotAtom, fslot, f);
    }
    // the flags checked every 100th call (a synchronisation): the OpenMM plugin, which has no reporting points of its own
    int checkCount = 0;
    void checkFlagsIfDue(cudaStream_t st) {
        cudaStreamCaptureStatus cs; CK(cudaStreamIsCapturing(st, &cs)); if (cs != cudaStreamCaptureStatusNone) return;   // (inside an integrator's graph)
        if (++checkCount % 100) return; CK(cudaStreamSynchronize(st)); checkFlags("OpenMM plugin");
    }
    // the flags a run must check (fails loudly): list overflow, spread overflow
    // a list past its room is not an error now (its groups were computed directly): the lists grown to what was wanted
    // and a quarter more, stale until the next rebuild (listsStale: the owner rebuilds, and drops graphs holding the old)
    bool listsStale = false, growOnOverflow = false, needSetup = false;   // (growOnOverflow: the owner rebuilds and recaptures on listsStale)
    bool growLists() {
        if (!govf || sorted) return false;
        int want = 0; CK(cudaMemcpy(&want, govf + 2 * (size_t)maxGroups + 1, 4, cudaMemcpyDeviceToHost));
        if (want <= lcap) return false;
        if (!growOnOverflow) omm::fail("omm: a group's list needs %d entries, past %d", want, lcap);   // (omm-md: its graphs hold the lists)
        CK(cudaDeviceSynchronize());
        lcap = ((int)(1.25 * want) + 31) / 32 * 32; hPC->lcap = lcap; uploadPC(0); allocLists();
        CK(cudaMemset(govf + 2 * (size_t)maxGroups + 1, 0, 4)); CK(cudaDeviceSynchronize());
        listsStale = true; return true;
    }
    void checkFlags(const char* where) {
        growLists();
        int a = 0, b = 0;
        CK(cudaMemcpy(&a, ovf, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&b, spov, 4, cudaMemcpyDeviceToHost));
        if (blown) { int z = 0; CK(cudaMemcpy(&z, blown, 4, cudaMemcpyDeviceToHost));
                     if (z) { int o = 0; CK(cudaMemcpy(blown, &o, 4, cudaMemcpyHostToDevice)); omm::fail("omm (%s): a particle's position is not a number, or it moved more than half the box between two builds of the pair list - the simulation is unstable (the time step, the constraints, the starting structure)", where); } }
        // a layout past its room (a column past what its sort takes, the slots past theirs) was not taken (layoutCommit):
        // for an owner that can, the engine built again for where the atoms are (needSetup)
        if (growOnOverflow && ((a >= 500000 && a < 600000) || (a >= 200000 && a < 300000))) { int z = 0; CK(cudaMemcpy(ovf, &z, 4, cudaMemcpyHostToDevice)); needSetup = listsStale = true; a = 0; }
        if (a >= 800000) { omm::fail("omm (%s): a column takes %d atoms, past its %d (the sorted layout: narrower columns, --col)", where, a - 800000, cap); }
        if (a >= 700000) { omm::fail("omm (%s): %d atoms moved into one column in a step, past %d", where, a - 700000, SINB); }
        if (a >= 500000) { omm::fail("omm (%s): the columns need more slots than the %d allocated (many gaps in z: groups closed early)", where, maxSlots); }
        if (a >= 400000) { omm::fail("omm (%s): an atom's exception partners span more than %d groups", where, EXG); }
        if (a >= 200000) { omm::fail("omm (%s): a column holds %d atoms, past %d", where, a - 200000, COLMAX); }
        if (a >= 100000) { omm::fail("omm (%s): a group has %d candidate groups, past %d", where, a - 100000, GCAP); }
        if (a) { omm::fail("omm (%s): a group's list needs %d entries, past %d", where, a, lcap); }
        if (b >= 300000) { int z = 0; CK(cudaMemcpy(spov, &z, 4, cudaMemcpyHostToDevice)); listsStale = true; }   // (a spread tile past its room spread straight into the mesh: a re-sort brings the atoms back to their columns)

    }
};

}  // namespace omm
