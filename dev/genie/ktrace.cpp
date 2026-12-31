// (genie) CUPTI activity-only kernel tracer for cf-af3.
//
// Activity records only - no performance counters - so it works on cards where
// `ncu` fails with ERR_NVGPUCTRPERM, and it needs no special privileges.
//
//   g++ -O2 -fPIC -shared -o libktrace.so ktrace.cpp \
//       -I/usr/local/cuda/targets/x86_64-linux/include \
//       -L/usr/local/cuda/targets/x86_64-linux/lib -lcupti
//
//   KT_OUT=k.csv [KT_RAW=k.raw.csv] [KT_SMS=132] \
//     LD_PRELOAD=./libktrace.so cf-af3 <args>
//
// KT_OUT  per-kernel aggregate, sorted by total time:
//   ms,share_pct,calls,us_per_call,ctaMin,ctaMax,block,regs,smem,waves,kernel
//   The header line carries wall_ns, busy_ns (union of kernel spans),
//   sum_kernel_ns and idle_pct. `waves` is ctaMax/KT_SMS, a scheduling hint
//   only: it ignores how many CTAs are co-resident per SM, so a kernel with
//   waves > 1 and a low register/smem footprint may still be fully resident.
//
// KT_RAW  one row per kernel launch: start_ns,end_ns,stream,kernel.
//   This is the useful one for overlap questions. Sort by start, split the
//   timeline at gaps of a few ms to isolate one warm call, then compare the
//   sum of (end-start) with the union of the spans inside that single call.
//   sum/union is the mean number of kernels resident at once; comparing a sum
//   from one run with a wall time from another does not measure that.
//
// Names are mangled; pipe through c++filt. The full template specialization is
// preserved, so this also settles whether a switch changed the launched
// specialization when the output bytes are identical by design.
#include <cupti.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {
struct Agg {
  unsigned long long ns = 0, n = 0;
  unsigned ctaMin = 0xffffffffu, ctaMax = 0, blk = 0, regs = 0, smem = 0;
};
struct Raw { unsigned long long s, e; unsigned stream; int name; };

std::map<std::string, Agg> g_agg;
std::map<std::string, int> g_nameIdx;
std::vector<std::string> g_names;
std::vector<Raw> g_raw;
std::vector<std::pair<unsigned long long, unsigned long long>> g_spans;
std::mutex g_mu;
unsigned long long g_first = 0, g_last = 0, g_busy = 0;
bool g_wantRaw = false;

void bufReq(uint8_t** buf, size_t* size, size_t* maxRecs) {
  const size_t sz = 8u << 20;
  *buf = (uint8_t*)aligned_alloc(4096, sz);
  *size = sz;
  *maxRecs = 0;
}

void bufDone(CUcontext, uint32_t, uint8_t* buf, size_t, size_t valid) {
  CUpti_Activity* rec = nullptr;
  std::lock_guard<std::mutex> lk(g_mu);
  while (cuptiActivityGetNextRecord(buf, valid, &rec) == CUPTI_SUCCESS) {
    if (rec->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL &&
        rec->kind != CUPTI_ACTIVITY_KIND_KERNEL)
      continue;
    auto* k = (CUpti_ActivityKernel9*)rec;
    const char* nm = k->name ? k->name : "?";
    const unsigned long long ks = k->start, ke = k->end;

    Agg& a = g_agg[nm];
    a.ns += ke - ks;
    a.n += 1;
    const unsigned ctas = (unsigned)k->gridX * (unsigned)k->gridY * (unsigned)k->gridZ;
    if (ctas < a.ctaMin) a.ctaMin = ctas;
    if (ctas > a.ctaMax) a.ctaMax = ctas;
    a.blk = (unsigned)k->blockX * (unsigned)k->blockY * (unsigned)k->blockZ;
    a.regs = k->registersPerThread;
    a.smem = (unsigned)(k->staticSharedMemory + k->dynamicSharedMemory);

    if (!g_first || ks < g_first) g_first = ks;
    if (ke > g_last) g_last = ke;
    g_spans.emplace_back(ks, ke);

    if (g_wantRaw) {
      auto it = g_nameIdx.find(nm);
      int idx;
      if (it == g_nameIdx.end()) {
        idx = (int)g_names.size();
        g_names.emplace_back(nm);
        g_nameIdx[nm] = idx;
      } else {
        idx = it->second;
      }
      g_raw.push_back(Raw{ks, ke, (unsigned)k->streamId, idx});
    }
  }
  free(buf);
}

unsigned long long unionNs(std::vector<std::pair<unsigned long long, unsigned long long>>& v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  unsigned long long u = 0, cs = v[0].first, ce = v[0].second;
  for (size_t i = 1; i < v.size(); ++i) {
    if (v[i].first > ce) { u += ce - cs; cs = v[i].first; ce = v[i].second; }
    else if (v[i].second > ce) { ce = v[i].second; }
  }
  return u + (ce - cs);
}

void dump() {
  std::lock_guard<std::mutex> lk(g_mu);
  g_busy = unionNs(g_spans);

  if (const char* out = getenv("KT_OUT")) {
    FILE* f = fopen(out, "w");
    if (f) {
      std::vector<std::pair<std::string, Agg>> v(g_agg.begin(), g_agg.end());
      std::sort(v.begin(), v.end(),
                [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
      unsigned long long tot = 0;
      for (const auto& p : v) tot += p.second.ns;
      const unsigned long long wall = g_last > g_first ? g_last - g_first : 0;
      fprintf(f, "# wall_ns=%llu busy_ns=%llu sum_kernel_ns=%llu idle_pct=%.2f\n", wall, g_busy,
              tot, wall ? 100.0 * (1.0 - (double)g_busy / (double)wall) : 0.0);
      fprintf(f, "ms,share_pct,calls,us_per_call,ctaMin,ctaMax,block,regs,smem,waves,kernel\n");
      const double sms = getenv("KT_SMS") ? atof(getenv("KT_SMS")) : 132.0;
      for (const auto& p : v) {
        const Agg& a = p.second;
        fprintf(f, "%.3f,%.3f,%llu,%.2f,%u,%u,%u,%u,%u,%.2f,\"%s\"\n", a.ns / 1e6,
                tot ? 100.0 * a.ns / tot : 0.0, a.n, a.n ? a.ns / 1e3 / a.n : 0.0,
                a.ctaMin == 0xffffffffu ? 0u : a.ctaMin, a.ctaMax, a.blk, a.regs, a.smem,
                sms > 0 ? a.ctaMax / sms : 0.0, p.first.c_str());
      }
      fclose(f);
    }
  }

  if (const char* rp = getenv("KT_RAW")) {
    FILE* g = fopen(rp, "w");
    if (g) {
      fprintf(g, "start_ns,end_ns,stream,kernel\n");
      for (const auto& r : g_raw)
        fprintf(g, "%llu,%llu,%u,\"%s\"\n", r.s, r.e, r.stream, g_names[(size_t)r.name].c_str());
      fclose(g);
    }
  }
}

struct Init {
  Init() {
    g_wantRaw = getenv("KT_RAW") != nullptr;
    cuptiActivityRegisterCallbacks(bufReq, bufDone);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    atexit([] { cuptiActivityFlushAll(1); dump(); });
  }
} g_init;
}  // namespace
