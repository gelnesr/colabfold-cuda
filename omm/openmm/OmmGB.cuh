// OmmCalcCustomGBKernel: a CustomGBForce on the device in omm's own kernels, for a System with omm's force - the
// implicit solvents' shape (OpenMM's app: GBn2, GBn, OBC1/2, HCT): one computed value summed over pairs, then values of
// each atom alone, energy terms of each atom alone and of pairs. OpenMM's own kernel (its CUDA platform's factory's)
// keeps every other shape, and every System without omm's force or over several GPUs.
// Five passes, OpenMM's order: the pair value (P1: a warp a pair of 32-atom tiles, every pair once - both atoms'
// shares of it), the atoms' values and their own energy terms (P2), the pair energy terms - their forces, and their
// derivatives by the atoms' values (P3), the chain through the atoms' values back to the pair value's (P4), and the
// pair value's forces from its derivative (P5). The expressions are compiled at the context's start (NVRTC, OpenMM's
// expression utilities); every launch is on OpenMM's stream, with nothing read back except the energy when asked - so
// omm's integrator takes it into its graphs. Positions as OpenMM's kernels read them (posq, float), forces into its
// fixed-point buffer, OpenMM's atom order throughout (the parameters by atomIndex: a reorder needs nothing redone).
#include "openmm/CustomGBForce.h"
#include "openmm/GBSAOBCForce.h"
#include "openmm/cuda/CudaKernelFactory.h"
#include "openmm/cuda/CudaExpressionUtilities.h"
#include "lepton/Parser.h"
#include "lepton/ParsedExpression.h"
#include "lepton/Operation.h"
#include "lepton/ExpressionTreeNode.h"

namespace OmmPlugin {

class OmmCalcCustomGBKernel : public CalcCustomGBForceKernel {
    OmmCtxGuard ctxGuard;   // (first: destroyed last)
public:
    OmmCalcCustomGBKernel(std::string name, const Platform& platform, CudaContext& cu, ContextImpl& context)
        : CalcCustomGBForceKernel(name, platform), cu(cu), context(context) {}
    ~OmmCalcCustomGBKernel() {
        ctxGuard.enter(cu);
        for (void* p : bufs) cudaFree(p);
    }
    // (why not omm's - for the note at the context's start; empty: omm's)
    static std::string unsupported(const CustomGBForce& f, const CudaContext& cu) {
        if (f.getNonbondedMethod() == CustomGBForce::CutoffPeriodic) return "a periodic cutoff";
        if (cu.getUseDoublePrecision()) return "double precision";
        if (f.getNumEnergyParameterDerivatives()) return "energy derivatives by its global parameters";
        if (f.getNumComputedValues() == 0) return "no computed values";
        std::string nm, ex; CustomGBForce::ComputationType t;
        for (int k = 0; k < f.getNumComputedValues(); k++) {
            f.getComputedValueParameters(k, nm, ex, t);
            if ((k == 0) != (t != CustomGBForce::SingleParticle)) return "a computed value over pairs other than the first";
            if (t == CustomGBForce::ParticlePair && f.getNumExclusions()) return "exclusions";
        }
        for (int k = 0; k < f.getNumEnergyTerms(); k++) {
            f.getEnergyTermParameters(k, ex, t);
            if (t == CustomGBForce::ParticlePair && f.getNumExclusions()) return "exclusions";
        }
        return "";
    }
    void initialize(const System& sys, const CustomGBForce& f) override {
        const std::string why = unsupported(f, cu);
        if (!why.empty()) { fallback(sys, f, why.c_str()); return; }
        ContextSelector selector(cu);
        n = sys.getNumParticles(); npar = f.getNumPerParticleParameters(); nval = f.getNumComputedValues(); ng = f.getNumGlobalParameters();
        cutoff = f.getNonbondedMethod() == CustomGBForce::CutoffNonPeriodic; rc = f.getCutoffDistance();
        // tabulated functions: OpenMM's placeholders for the parser, their coefficients on the device, macros naming them
        std::map<std::string, Lepton::CustomFunction*> fns; std::vector<const TabulatedFunction*> tfs; std::vector<std::pair<std::string, std::string>> fnames; std::string tdefs; std::vector<void*> tptr;
        for (int q = 0; q < f.getNumTabulatedFunctions(); q++) {
            const TabulatedFunction& tf = f.getTabulatedFunction(q); int width; const std::vector<float> cf = cu.getExpressionUtilities().computeFunctionCoefficients(tf, width);
            fns[f.getTabulatedFunctionName(q)] = cu.getExpressionUtilities().getFunctionPlaceholder(tf); tfs.push_back(&tf);
            fnames.push_back({f.getTabulatedFunctionName(q), "ommTab" + std::to_string(q)});
            tdefs += "#define ommTab" + std::to_string(q) + " ((const float" + (width == 1 ? std::string("") : std::to_string(width)) + "*) tabs[" + std::to_string(q) + "])\n";
            tptr.push_back(up(cf.data(), cf.size() * 4));
        }
        if (!tptr.empty()) tabs = (void**)up(tptr.data(), tptr.size() * sizeof(void*));
        for (auto& [k, v] : fns) placeholders.push_back(v);
        std::vector<std::string> pn(npar), vn(nval), gn(ng);
        for (int k = 0; k < npar; k++) pn[k] = f.getPerParticleParameterName(k);
        for (int k = 0; k < ng; k++) gn[k] = f.getGlobalParameterName(k);
        std::vector<std::string> vex(nval); std::vector<CustomGBForce::ComputationType> vty(nval);
        for (int k = 0; k < nval; k++) f.getComputedValueParameters(k, vn[k], vex[k], vty[k]);
        auto parse = [&](const std::string& e) { return Lepton::Parser::parse(e, fns).optimize(); };
        // (an expression of an atom's position - x, y, z - is OpenMM's own kernel's: checked here, where the parse is)
        auto usesPosition = [&](const Lepton::ParsedExpression& p) { std::set<std::string> v; collect(p.getRootNode(), v); return v.count("x") || v.count("y") || v.count("z"); };
        auto num = [](int k) { return std::to_string(k); };
        // the variables: a pair's per-atom names with 1 and 2 (P1, P2, V1, V2), an atom's alone (P, V), the globals (gl)
        std::map<std::string, std::string> pairVars, atomVars;
        pairVars["r"] = "r"; for (int k = 0; k < npar; k++) { pairVars[pn[k] + "1"] = "P1[" + num(k) + "]"; pairVars[pn[k] + "2"] = "P2[" + num(k) + "]"; atomVars[pn[k]] = "P[" + num(k) + "]"; }
        for (int k = 0; k < nval; k++) { pairVars[vn[k] + "1"] = "V1[" + num(k) + "]"; pairVars[vn[k] + "2"] = "V2[" + num(k) + "]"; atomVars[vn[k]] = "V[" + num(k) + "]"; }
        for (int k = 0; k < ng; k++) { pairVars[gn[k]] = "gl[" + num(k) + "]"; atomVars[gn[k]] = "gl[" + num(k) + "]"; }
        auto& EU = cu.getExpressionUtilities();
        auto code = [&](std::map<std::string, Lepton::ParsedExpression>& ex, std::map<std::string, std::string>& vars, const std::string& prefix) { return EU.createExpressions(ex, vars, tfs, fnames, prefix, "float"); };
        // P1: the pair value and its derivative by r (P5)
        const Lepton::ParsedExpression v0 = parse(vex[0]);
        std::string pairValue, pairValueDr;
        { std::map<std::string, Lepton::ParsedExpression> e; e["val = "] = v0; pairValue = code(e, pairVars, "pv"); }
        { std::map<std::string, Lepton::ParsedExpression> e; e["dval = "] = v0.differentiate("r").optimize(); pairValueDr = code(e, pairVars, "pd"); }
        // P2: the atoms' values in order, their own energy terms and those terms' derivatives by each value (into dEdV);
        // P4: each value's derivative by the ones before it, for the chain
        std::string atomValues, atomEnergy, chain;
        for (int k = 1; k < nval; k++) {
            const Lepton::ParsedExpression vk = parse(vex[k]); if (usesPosition(vk)) { fallback(sys, f, "an atom's position in a computed value"); return; }
            std::map<std::string, Lepton::ParsedExpression> e; e["V[" + num(k) + "] = "] = vk; atomValues += "    {\n" + code(e, atomVars, "av" + num(k)) + "    }\n";
            std::map<std::string, Lepton::ParsedExpression> d;
            for (int j = 0; j < k; j++) d["dvdv[" + num(j) + "] = "] = vk.differentiate(vn[j]).optimize();
            chain = "    {\n        float dvdv[" + num(k) + "];\n" + code(d, atomVars, "cv" + num(k)) + "        for (int j = 0; j < " + num(k) + "; j++) D[j] += D[" + num(k) + "]*dvdv[j];\n    }\n" + chain;   // (latest first)
        }
        std::vector<std::string> pairTerms;
        std::string pairEnergy;
        for (int k = 0, a = 0, p = 0; k < f.getNumEnergyTerms(); k++) {
            std::string ex; CustomGBForce::ComputationType t; f.getEnergyTermParameters(k, ex, t);
            const Lepton::ParsedExpression e = parse(ex); if (usesPosition(e)) { fallback(sys, f, "an atom's position in an energy term"); return; }
            std::map<std::string, Lepton::ParsedExpression> m;
            if (t == CustomGBForce::SingleParticle) {
                m["eT = "] = e; for (int j = 0; j < nval; j++) m["dT[" + num(j) + "] = "] = e.differentiate(vn[j]).optimize();
                atomEnergy += "    {\n        float eT, dT[" + num(nval) + "];\n" + code(m, atomVars, "ae" + num(a++)) + "        en += eT; for (int j = 0; j < NVAL; j++) D[j] += dT[j];\n    }\n";
            } else {
                m["eT = "] = e; m["dTr = "] = e.differentiate("r").optimize();
                for (int j = 0; j < nval; j++) { m["d1[" + num(j) + "] = "] = e.differentiate(vn[j] + "1").optimize(); m["d2[" + num(j) + "] = "] = e.differentiate(vn[j] + "2").optimize(); }
                pairEnergy += "        {\n            float eT, dTr, d1[NVAL], d2[NVAL];\n" + code(m, pairVars, "pe" + num(p++)) +
                              "            eSum += eT; dEdr += dTr; for (int j = 0; j < NVAL; j++) { Di[j] += d1[j]; Dj[j] += d2[j]; }\n        }\n";
            }
        }
        char defs[512]; snprintf(defs, sizeof defs, "#define NPAR %d\n#define NVAL %d\n#define NG %d\n#define CUTOFF %d\n#define RC2 ((float) %.9g)\n", std::max(npar, 1), nval, std::max(ng, 1), cutoff ? 1 : 0, rc * rc);
        const std::string src = std::string(defs) + tdefs + kernelSource(pairValue, pairValueDr, atomValues, atomEnergy, chain, pairEnergy);
        CUmodule m = cu.createModule(src);
        kValue = cu.getKernel(m, "gbPairValue"); kAtom = cu.getKernel(m, "gbAtom"); kPairE = cu.getKernel(m, "gbPairEnergy"); kChain = cu.getKernel(m, "gbChain"); kPairF = cu.getKernel(m, "gbPairForce");
        prm = (float*)up(nullptr, (size_t)n * std::max(npar, 1) * 4); val = (float*)up(nullptr, (size_t)n * nval * 4); dEdV = (float*)up(nullptr, (size_t)n * nval * 4);
        gl = (float*)up(nullptr, std::max(ng, 1) * 4); energy = (double*)up(nullptr, 8);
        copyParameters(f);
        for (int k = 0; k < ng; k++) gname.push_back(gn[k]);
        hgl.assign(std::max(ng, 1), std::nanf(""));
        ommSharedOf(cu).deviceForces.insert(&f);
        fprintf(stderr, "OmmCustomGB: the System's CustomGBForce in omm's own kernels (%d atoms, %d values, %s)\n", n, nval, cutoff ? "a cutoff without images" : "every pair");   // (once a context)
    }
    double execute(ContextImpl& context, bool includeForces, bool includeEnergy) override {
        if (inner) return inner->execute(context, includeForces, includeEnergy);
        ContextSelector selector(cu);
        const CUstream st = cu.getCurrentStream();
        // (the globals uploaded when they change - outside a graph's capture: a change inside one is refused below)
        bool changed = false; for (int k = 0; k < ng; k++) { const float v = (float)context.getParameter(gname[k]); if (!(v == hgl[k])) { hgl[k] = v; changed = true; } }
        if (changed) {
            cudaStreamCaptureStatus cs; CK(cudaStreamIsCapturing((cudaStream_t)st, &cs));
            if (cs != cudaStreamCaptureStatusNone) throw OpenMMException("OmmCustomGB: a global parameter changed inside a captured graph");
            CK(cudaMemcpyAsync(gl, hgl.data(), ng * 4, cudaMemcpyHostToDevice, (cudaStream_t)st)); CK(cudaStreamSynchronize((cudaStream_t)st));
        }
        CK(cudaMemsetAsync(val, 0, (size_t)n * nval * 4, (cudaStream_t)st));
        if (includeEnergy) CK(cudaMemsetAsync(energy, 0, 8, (cudaStream_t)st));
        const int T = (n + 31) / 32; long long pairsT = (long long)T * (T + 1) / 2;
        const int pairBlocks = (int)((pairsT * 32 + 127) / 128), atomBlocks = (n + 127) / 128;
        const float4* posq = (const float4*)cu.getPosq().getDevicePointer(); const int* atomIndex = (const int*)cu.getAtomIndexArray().getDevicePointer();
        unsigned long long* force = (unsigned long long*)cu.getLongForceBuffer().getDevicePointer(); int pad = cu.getPaddedNumAtoms();
        double* en = includeEnergy ? energy : nullptr; int nn = n; int tt = T; long long pp = pairsT;
        void* a1[] = {&nn, &tt, &pp, &posq, &atomIndex, &prm, &val, &tabs, &gl};
        launch(kValue, pairBlocks, a1, st);
        void* a2[] = {&nn, &atomIndex, &prm, &val, &dEdV, &tabs, &gl, &en};
        launch(kAtom, atomBlocks, a2, st);
        void* a3[] = {&nn, &tt, &pp, &posq, &atomIndex, &prm, &val, &dEdV, &tabs, &gl, &force, &pad, &en};
        launch(kPairE, pairBlocks, a3, st);
        void* a4[] = {&nn, &atomIndex, &prm, &val, &dEdV, &tabs, &gl};
        launch(kChain, atomBlocks, a4, st);
        void* a5[] = {&nn, &tt, &pp, &posq, &atomIndex, &prm, &val, &dEdV, &tabs, &gl, &force, &pad};
        launch(kPairF, pairBlocks, a5, st);
        if (!includeEnergy) return 0;
        double e = 0; CK(cudaMemcpyAsync(&e, energy, 8, cudaMemcpyDeviceToHost, (cudaStream_t)st)); CK(cudaStreamSynchronize((cudaStream_t)st));
        return e;
    }
    void copyParametersToContext(ContextImpl& context, const CustomGBForce& f) override {
        if (inner) { inner->copyParametersToContext(context, f); return; }
        if (f.getNumParticles() != n) throw OpenMMException("OmmCustomGB: updateParametersInContext: the number of particles changed");
        ContextSelector selector(cu); copyParameters(f);
    }
private:
    CudaContext& cu; ContextImpl& context;
    std::unique_ptr<CalcCustomGBForceKernel> inner;   // (OpenMM's own, for a shape this one does not take)
    int n = 0, npar = 0, nval = 0, ng = 0; bool cutoff = false; double rc = 0;
    CUfunction kValue = nullptr, kAtom = nullptr, kPairE = nullptr, kChain = nullptr, kPairF = nullptr;
    float *prm = nullptr, *val = nullptr, *dEdV = nullptr, *gl = nullptr; double* energy = nullptr; void** tabs = nullptr;
    std::vector<std::string> gname; std::vector<float> hgl; std::vector<void*> bufs; std::vector<Lepton::CustomFunction*> placeholders;
    void* up(const void* h, size_t bytes) {
        void* d = nullptr; CK(cudaMalloc(&d, std::max(bytes, (size_t)16))); if (h) CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice)); bufs.push_back(d); return d;
    }
    void fallback(const System& sys, const CustomGBForce& f, const char* why) {
        fprintf(stderr, "OmmCustomGB: the System's CustomGBForce is OpenMM's own kernel's (%s)\n", why);
        for (void* p : bufs) cudaFree(p); bufs.clear(); tabs = nullptr;
        inner.reset(dynamic_cast<CalcCustomGBForceKernel*>(CudaKernelFactory().createKernelImpl(getName(), getPlatform(), context)));
        if (!inner) throw OpenMMException("OmmCustomGB: OpenMM's CUDA platform made no CustomGBForce kernel");
        inner->initialize(sys, f);
    }
    static void collect(const Lepton::ExpressionTreeNode& node, std::set<std::string>& v) {
        if (node.getOperation().getId() == Lepton::Operation::VARIABLE) v.insert(node.getOperation().getName());
        for (const auto& c : node.getChildren()) collect(c, v);
    }
    void copyParameters(const CustomGBForce& f) {   // (in single precision, as OpenMM's kernel holds them)
        std::vector<float> h((size_t)n * std::max(npar, 1), 0.f); std::vector<double> pv;
        for (int a = 0; a < n; a++) { f.getParticleParameters(a, pv); for (int k = 0; k < npar; k++) h[(size_t)a * npar + k] = (float)pv[k]; }
        CK(cudaMemcpy(prm, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    }
    void launch(CUfunction k, int blocks, void** args, CUstream st) {
        const CUresult r = cuLaunchKernel(k, blocks, 1, 1, 128, 1, 1, 0, st, args, nullptr);
        if (r != CUDA_SUCCESS) { const char* nm = nullptr; cuGetErrorName(r, &nm); throw OpenMMException(std::string("OmmCustomGB: a kernel could not be launched: ") + (nm ? nm : "?")); }
    }
    // the kernels: a pair pass is a warp a pair of tiles (I <= J; on the diagonal each pair once, i < j), lane l holding
    // atom J*32+l and the tile I's atoms passing around the warp - each lane's I atom, its parameters and values and its
    // sums, handed on a lane at each of 32 turns, so every lane meets every I atom once and the sums come home
    static std::string kernelSource(const std::string& pairValue, const std::string& pairValueDr, const std::string& atomValues,
                                    const std::string& atomEnergy, const std::string& chain, const std::string& pairEnergy) {
        return std::string(R"GB(
__device__ __forceinline__ void tileOf(long long w, int& I, int& J) {   // (the w-th pair of tiles, I <= J, J by J)
    int j = (int) ((sqrt(8.0*(double) w+1.0)-1.0)*0.5); while ((long long) (j+1)*(j+2)/2 <= w) j++; while ((long long) j*(j+1)/2 > w) j--;
    J = j; I = (int) (w-(long long) j*(j+1)/2);
}
__device__ __forceinline__ void addForce(unsigned long long* f, int k, int pad, float x, float y, float z) {
    if (x != 0.f) atomicAdd(f+k, (unsigned long long) __double2ll_rn((double) x*4294967296.0));
    if (y != 0.f) atomicAdd(f+k+pad, (unsigned long long) __double2ll_rn((double) y*4294967296.0));
    if (z != 0.f) atomicAdd(f+k+2*pad, (unsigned long long) __double2ll_rn((double) z*4294967296.0));
}
#define TILE_START \
    const long long w = ((long long) blockIdx.x*blockDim.x+threadIdx.x) >> 5; const int l = threadIdx.x & 31; \
    if (w >= pairsT) return; \
    int I, J; tileOf(w, I, J); const bool diag = I == J; \
    const int j = J*32+l, iOwn = I*32+l; const bool jLive = j < n, iLive = iOwn < n; \
    float gl[NG]; for (int q = 0; q < NG; q++) gl[q] = glob[q]; \
    const int wl = threadIdx.x >> 5; __shared__ float4 sPos[4][32]; __shared__ float sPar[4][32*NPAR]; \
    float4 pj = jLive ? posq[j] : make_float4(0, 0, 0, 0); sPos[wl][l] = iLive ? posq[iOwn] : make_float4(0, 0, 0, 0); \
    float P2[NPAR], P1[NPAR]; \
    for (int q = 0; q < NPAR; q++) { P2[q] = jLive ? prm[(size_t) atomIndex[j]*NPAR+q] : 0.f; sPar[wl][l*NPAR+q] = iLive ? prm[(size_t) atomIndex[iOwn]*NPAR+q] : 0.f; } \
    __syncwarp();
// (the turn's I atom, t, from the warp's shared memory: its position and parameters - lanes on distinct atoms, no conflict)
#define I_ATOM(s) const int t = (l+(s)) & 31; const float4 pi = sPos[wl][t]; for (int q = 0; q < NPAR; q++) P1[q] = sPar[wl][t*NPAR+q];
#define TURN(x) __shfl_sync(0xffffffffu, x, (l+1) & 31)
// (the pair (i, j): i the turn's I atom - its own lane at turn 0 - and j the lane's; live and, on the diagonal, i < j)
#define PAIR_OK(s) (jLive && I*32+((l+(s)) & 31) < n && (!diag || ((l+(s)) & 31) < l))
extern "C" __global__ void gbPairValue(int n, int T, long long pairsT, const float4* __restrict__ posq, const int* __restrict__ atomIndex, const float* __restrict__ prm,
        float* val, void** tabs, const float* __restrict__ glob) {
    TILE_START
    float accI = 0.f, accJ = 0.f;
    for (int s = 0; s < 32; s++) {
        I_ATOM(s)
        if (PAIR_OK(s)) {
            const float dx = pi.x-pj.x, dy = pi.y-pj.y, dz = pi.z-pj.z, r2 = dx*dx+dy*dy+dz*dz;
            if (!CUTOFF || r2 < RC2) {
                const float r = sqrtf(r2);
                // the I atom's share: its value with it as atom 1
                { float val; )GB") + swap12(pairValue) + R"GB(
                  accI += val; }
                // the lane's: atom 1 the lane's own
                { float val; )GB" + pairValueJ(pairValue) + R"GB(
                  accJ += val; }
            }
        }
        accI = TURN(accI);
    }
    if (iLive && accI != 0.f) atomicAdd(&val[(size_t) iOwn*NVAL], accI);
    if (jLive && accJ != 0.f) atomicAdd(&val[(size_t) j*NVAL], accJ);
}
extern "C" __global__ void gbAtom(int n, const int* __restrict__ atomIndex, const float* __restrict__ prm, float* val, float* dEdV, void** tabs, const float* __restrict__ glob, double* energy) {
    const int k = blockIdx.x*blockDim.x+threadIdx.x;
    float en = 0.f;
    if (k < n) {
        float gl[NG]; for (int q = 0; q < NG; q++) gl[q] = glob[q];
        float P[NPAR], V[NVAL], D[NVAL];
        for (int q = 0; q < NPAR; q++) P[q] = prm[(size_t) atomIndex[k]*NPAR+q];
        V[0] = val[(size_t) k*NVAL]; for (int q = 0; q < NVAL; q++) D[q] = 0.f;
)GB" + atomValues + atomEnergy + R"GB(
        for (int q = 1; q < NVAL; q++) val[(size_t) k*NVAL+q] = V[q];
        for (int q = 0; q < NVAL; q++) dEdV[(size_t) k*NVAL+q] = D[q];
    }
    if (energy) { double e = en; for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o); if ((threadIdx.x & 31) == 0 && e != 0) atomicAdd(energy, e); }
}
extern "C" __global__ void gbPairEnergy(int n, int T, long long pairsT, const float4* __restrict__ posq, const int* __restrict__ atomIndex, const float* __restrict__ prm,
        const float* __restrict__ val, float* dEdV, void** tabs, const float* __restrict__ glob, unsigned long long* force, int pad, double* energy) {
    TILE_START
    float V1[NVAL], V2[NVAL], Di[NVAL], Dj[NVAL]; __shared__ float sVal[4][32*NVAL];
    for (int q = 0; q < NVAL; q++) { V2[q] = jLive ? val[(size_t) j*NVAL+q] : 0.f; sVal[wl][l*NVAL+q] = iLive ? val[(size_t) iOwn*NVAL+q] : 0.f; Di[q] = Dj[q] = 0.f; }
    __syncwarp();
    float fix = 0.f, fiy = 0.f, fiz = 0.f, fjx = 0.f, fjy = 0.f, fjz = 0.f; float e = 0.f;
    for (int s = 0; s < 32; s++) {
        I_ATOM(s)
        for (int q = 0; q < NVAL; q++) V1[q] = sVal[wl][t*NVAL+q];
        if (PAIR_OK(s)) {
            const float dx = pi.x-pj.x, dy = pi.y-pj.y, dz = pi.z-pj.z, r2 = dx*dx+dy*dy+dz*dz;
            if (!CUTOFF || r2 < RC2) {
                const float r = sqrtf(r2); float eSum = 0.f, dEdr = 0.f;
)GB" + pairEnergy + R"GB(
                e += eSum;
                const float fr = r > 0.f ? -dEdr/r : 0.f;   // (the force on i along (i - j))
                fix += fr*dx; fiy += fr*dy; fiz += fr*dz; fjx -= fr*dx; fjy -= fr*dy; fjz -= fr*dz;
            }
        }
        for (int q = 0; q < NVAL; q++) Di[q] = TURN(Di[q]);
        fix = TURN(fix); fiy = TURN(fiy); fiz = TURN(fiz);
    }
    if (iLive) { addForce(force, iOwn, pad, fix, fiy, fiz); for (int q = 0; q < NVAL; q++) if (Di[q] != 0.f) atomicAdd(&dEdV[(size_t) iOwn*NVAL+q], Di[q]); }
    if (jLive) { addForce(force, j, pad, fjx, fjy, fjz); for (int q = 0; q < NVAL; q++) if (Dj[q] != 0.f) atomicAdd(&dEdV[(size_t) j*NVAL+q], Dj[q]); }
    if (energy) { double ed = e; for (int o = 16; o; o >>= 1) ed += __shfl_xor_sync(0xffffffffu, ed, o); if (l == 0 && ed != 0) atomicAdd(energy, ed); }
}
extern "C" __global__ void gbChain(int n, const int* __restrict__ atomIndex, const float* __restrict__ prm, const float* __restrict__ val, float* dEdV, void** tabs, const float* __restrict__ glob) {
    const int k = blockIdx.x*blockDim.x+threadIdx.x; if (k >= n) return;
    float gl[NG]; for (int q = 0; q < NG; q++) gl[q] = glob[q];
    float P[NPAR], V[NVAL], D[NVAL];
    for (int q = 0; q < NPAR; q++) P[q] = prm[(size_t) atomIndex[k]*NPAR+q];
    for (int q = 0; q < NVAL; q++) { V[q] = val[(size_t) k*NVAL+q]; D[q] = dEdV[(size_t) k*NVAL+q]; }
)GB" + chain + R"GB(
    dEdV[(size_t) k*NVAL] = D[0];
}
extern "C" __global__ void gbPairForce(int n, int T, long long pairsT, const float4* __restrict__ posq, const int* __restrict__ atomIndex, const float* __restrict__ prm,
        const float* __restrict__ val, const float* __restrict__ dEdV, void** tabs, const float* __restrict__ glob, unsigned long long* force, int pad) {
    TILE_START
    __shared__ float sG[4][32]; sG[wl][l] = iLive ? dEdV[(size_t) iOwn*NVAL] : 0.f; const float Gj = jLive ? dEdV[(size_t) j*NVAL] : 0.f;
    __syncwarp();
    float fix = 0.f, fiy = 0.f, fiz = 0.f, fjx = 0.f, fjy = 0.f, fjz = 0.f;
    for (int s = 0; s < 32; s++) {
        I_ATOM(s)
        const float Gi = sG[wl][t];
        if (PAIR_OK(s)) {
            const float dx = pi.x-pj.x, dy = pi.y-pj.y, dz = pi.z-pj.z, r2 = dx*dx+dy*dy+dz*dz;
            if ((!CUTOFF || r2 < RC2) && r2 > 0.f) {
                const float r = sqrtf(r2); float g = 0.f;
                { float dval; )GB" + swap12(pairValueDr) + R"GB(
                  g += Gi*dval; }
                { float dval; )GB" + pairValueJ(pairValueDr) + R"GB(
                  g += Gj*dval; }
                const float fr = -g/r;
                fix += fr*dx; fiy += fr*dy; fiz += fr*dz; fjx -= fr*dx; fjy -= fr*dy; fjz -= fr*dz;
            }
        }
        fix = TURN(fix); fiy = TURN(fiy); fiz = TURN(fiz);
    }
    if (iLive) addForce(force, iOwn, pad, fix, fiy, fiz);
    if (jLive) addForce(force, j, pad, fjx, fjy, fjz);
}
)GB";
    }
    // the pair value's code reads P1 as atom 1 and P2 as atom 2: for the I atom's share as is (P1 the I atom's), for the
    // lane's share with the two swapped
    static std::string swap12(const std::string& c) { return c; }
    static std::string pairValueJ(const std::string& c) {
        std::string s = c; const std::string a = "P1[", b = "P2[", t = "P\x01[";
        auto rep = [&](const std::string& from, const std::string& to) { for (size_t p = s.find(from); p != std::string::npos; p = s.find(from, p + to.size())) s.replace(p, from.size(), to); };
        rep(a, t); rep(b, a); rep(t, b); return s;
    }
};

KernelImpl* createCustomGB(std::string name, const Platform& platform, CudaContext& cu, ContextImpl& context) { return new OmmCalcCustomGBKernel(name, platform, cu, context); }

// OmmCalcGBSAOBCKernel: OpenMM's GBSAOBCForce (OBC2 with the ACE surface term) as the CustomGBForce OpenMM's own
// documentation gives for it (CustomGBForce.h: the Born integral with its engulfed-sphere correction C, the offset 0.009 nm,
// alpha 1, beta 0.8, gamma 4.85), its dielectrics and surface energy as constants - so omm's kernels above take it. A
// periodic cutoff or double precision: OpenMM's own GBSAOBC kernel.
class OmmCalcGBSAOBCKernel : public CalcGBSAOBCForceKernel {
public:
    OmmCalcGBSAOBCKernel(std::string name, const Platform& platform, CudaContext& cu, ContextImpl& context)
        : CalcGBSAOBCForceKernel(name, platform), cu(cu), context(context) {}
    void initialize(const System& sys, const GBSAOBCForce& f) override {
        const char* why = f.getNonbondedMethod() == GBSAOBCForce::CutoffPeriodic ? "a periodic cutoff" : cu.getUseDoublePrecision() ? "double precision" : nullptr;
        if (why) {
            fprintf(stderr, "OmmCustomGB: the System's GBSAOBCForce is OpenMM's own kernel's (%s)\n", why);
            own.reset(dynamic_cast<CalcGBSAOBCForceKernel*>(CudaKernelFactory().createKernelImpl(getName(), getPlatform(), context)));
            if (!own) throw OpenMMException("OmmCustomGB: OpenMM's CUDA platform made no GBSAOBCForce kernel");
            own->initialize(sys, f); return;
        }
        custom = asCustom(f);
        gb = std::make_unique<OmmCalcCustomGBKernel>(CalcCustomGBForceKernel::Name(), getPlatform(), cu, context);
        gb->initialize(sys, *custom);
        ommSharedOf(cu).deviceForces.insert(&f);   // (the System's force: omm's integrator asks by it)
    }
    double execute(ContextImpl& c, bool includeForces, bool includeEnergy) override { return own ? own->execute(c, includeForces, includeEnergy) : gb->execute(c, includeForces, includeEnergy); }
    void copyParametersToContext(ContextImpl& c, const GBSAOBCForce& f) override {
        if (own) { own->copyParametersToContext(c, f); return; }
        custom = asCustom(f); gb->copyParametersToContext(c, *custom);
    }
private:
    CudaContext& cu; ContextImpl& context;
    std::unique_ptr<CalcGBSAOBCForceKernel> own; std::unique_ptr<OmmCalcCustomGBKernel> gb; std::unique_ptr<CustomGBForce> custom;
    static std::unique_ptr<CustomGBForce> asCustom(const GBSAOBCForce& f) {
        auto c = std::make_unique<CustomGBForce>();
        char b[512]; const double pre = 138.93545764438198 * (1 / f.getSoluteDielectric() - 1 / f.getSolventDielectric());
        c->addPerParticleParameter("q"); c->addPerParticleParameter("radius"); c->addPerParticleParameter("scale");
        c->addComputedValue("I", "step(r+sr2-or1)*0.5*(1/L-1/U+0.25*(1/U^2-1/L^2)*(r-sr2*sr2/r)+0.5*log(L/U)/r+C);"
                                 "U=r+sr2; C=2*(1/or1-1/L)*step(sr2-r-or1); L=max(or1, D); D=abs(r-sr2); sr2 = scale2*or2;"
                                 "or1 = radius1-0.009; or2 = radius2-0.009", CustomGBForce::ParticlePairNoExclusions);
        c->addComputedValue("B", "1/(1/or-tanh(1*psi-0.8*psi^2+4.85*psi^3)/radius); psi=I*or; or=radius-0.009", CustomGBForce::SingleParticle);
        snprintf(b, sizeof b, "%.17g*(radius+0.14)^2*(radius/B)^6-0.5*%.17g*q^2/B", 4 * M_PI * f.getSurfaceAreaEnergy(), pre);
        c->addEnergyTerm(b, CustomGBForce::SingleParticle);
        // (with a cutoff OpenMM's kernel shifts each pair's term to zero there - -pre q1 q2 (1/f - 1/rc), the self term
        // unshifted: measured, 8349.04 kJ/mol on DHFR's protein at 2 nm, pre/rc times the sum of q1 q2 inside it)
        if (f.getNonbondedMethod() == GBSAOBCForce::NoCutoff) snprintf(b, sizeof b, "-%.17g*q1*q2/f; f=sqrt(r^2+B1*B2*exp(-r^2/(4*B1*B2)))", pre);
        else snprintf(b, sizeof b, "-%.17g*q1*q2*(1/f-%.17g); f=sqrt(r^2+B1*B2*exp(-r^2/(4*B1*B2)))", pre, 1 / f.getCutoffDistance());
        c->addEnergyTerm(b, CustomGBForce::ParticlePairNoExclusions);
        c->setNonbondedMethod(f.getNonbondedMethod() == GBSAOBCForce::NoCutoff ? CustomGBForce::NoCutoff : CustomGBForce::CutoffNonPeriodic);
        c->setCutoffDistance(f.getCutoffDistance());
        for (int a = 0; a < f.getNumParticles(); a++) { double q, r, sc; f.getParticleParameters(a, q, r, sc); c->addParticle({q, r, sc}); }
        return c;
    }
};
KernelImpl* createGBSAOBC(std::string name, const Platform& platform, CudaContext& cu, ContextImpl& context) { return new OmmCalcGBSAOBCKernel(name, platform, cu, context); }

}  // namespace OmmPlugin
