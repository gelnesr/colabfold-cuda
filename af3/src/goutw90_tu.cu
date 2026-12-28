// goutw90_tu.cu - the width-generic grid-out kernel as its own unit, so iterating on it costs a
// relink rather than a rebuild. Carries only what the kernel needs: tr90's PTX helpers and gin90's
// m64n128k16 wgmma wrapper (the same one gout90_tu.cu defines).
#define LF_GOUTW90_TU 1
#include <cstdio>
#include "tu_common.cuh"
#include "tr90_ptx.cuh"
#ifndef LF_GIN90
#define LF_GIN90 LF_TR90
#endif

// gout90_tu.cu declares the same tr90 constants. Separate translation units in the real build, but
// test_goutw90.cu includes both to compare the kernels directly, so defer to its copy there.
#if !defined(LF_GOUT90_TU)
namespace tr90 {
constexpr int C = 128, I = 512, BM = 128, BH = 64, NHC = I / BH, KS = C / 16;
}
#endif

// gout90_tu.cu defines an identical gin90::mmaSS. The two live in separate translation units in the
// real build, but test_goutw90.cu includes both to compare the kernels directly, so skip ours there.
#if !defined(LF_GOUT90_TU)
namespace gin90 {
#if LF_GIN90
template <int OFFA, int OFFB, int SD = 1>
__device__ __forceinline__ void mmaSS(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
#endif
}  // namespace gin90
#endif  // !LF_GOUT90_TU


// The same m64n128k16 product on BF16 operands. wgmma needs both operands the same type, and the
// wide 16-bit path hands the output projection a bf16 gathered buffer (P16 is __nv_bfloat16 in the
// default build, pair16.h:21), so the f16 form cannot consume it. Shape, k and descriptors are
// identical - only the operand type in the instruction changes.
namespace gin90bf {
#if LF_GIN90
template <int OFFA, int OFFB, int SD = 1>
__device__ __forceinline__ void mmaSS(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
#endif
}  // (bf16 operands) namespace gin90bf


// The same accumulator shape on E4M3 operands. FP8 wgmma is m64n128k32 - k32, not k16 - and its
// operands are one byte, so a slab covers 128 k instead of 64. The BYTES work out identical:
// a gathered slab is 64 rows x 128 k x 1 = 8,192 as the f16 one is 64 x 64 x 2, a weight slab is
// 128 k x 128 n x 1 = 16,384 as the f16 one is 64 x 128 x 2, and a k-step is 32 bytes either way.
// So only the slab COUNT changes: KSL = Wd/128 rather than Wd/64.
namespace gin90e8 {
#if LF_GIN90
template <int OFFA, int OFFB, int SD = 1>
__device__ __forceinline__ void mmaSS(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

// The same instruction with its A operand in REGISTERS rather than shared memory. The transition
// needs it twice: the LayerNormed rows and the gated activation are both computed in registers and
// consumed immediately, so staging either through shared memory would cost bytes the layout does
// not have and a round trip it does not need. Four registers carry one k32 step of a 64-row tile.
// (gout90.cuh has the identical form as mma128e8, but gout90.cuh is not in this translation unit
// and goutw90 is deliberately independent of it - see the note at the top of goutw90.cuh.)
template <int OFF, int SD = 1>
__device__ __forceinline__ void mmaRS(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
// f16x2 pair -> packed e4m3 pair, round to nearest even, saturating. The transition quantises twice
// (the normalised rows and the gated activation) and both land on the e4m3 cells the exactness
// probe in issue 5 #8076843897 is built around.
__device__ __forceinline__ uint32_t e8x2h(uint32_t h2) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(h2)); return (uint32_t)r;
}
#endif
}  // namespace gin90e8

#include "goutw90.cuh"
#include "goutw90_pack.cuh"   // (the transition weight pack: e4m3, k-major)
#include "goutw90_kern.cuh"   // (goutwTransK: the projection with the transition fused in)
#include "goutw90_gin.cuh"    // (stage 2: the layout for folding the COLUMN projection in)

namespace goutw90 {

// The e4m3 entry point for pairtrack's FP8 grid-attention output projection. One instantiation a
// width; an unlisted width returns false and the caller keeps its cuBLAS GEMM, so adding 320/448/512
// later is additive and cannot break a model that works today.
bool tu_launchGoutwE8(const Params& p, int C, int Wd, int sms, cudaStream_t stream) {
  // NO #if LF_GIN90 here. This is host code, and LF_GIN90 comes from LF_TR90, which is gated on
  // __CUDA_ARCH_FEAT_SM90_ALL - defined only on the DEVICE pass. Guarding the dispatch on it made
  // this function "return false" in the host compilation, so goutw90K could never be launched at
  // all. The kernel's body is already guarded inside goutw90.cuh; the launch site must not be.
  // Measured threshold, not a guessed one. ABBA with six pairs a point, Protenix-2, f8a:
  //   n=200  +1.55%  95% CI [+0.99, +2.12]   a real regression
  //   n=250  -0.16%  95% CI [-0.60, +0.29]   indistinguishable from zero
  //   n>=300 -0.34% to -0.53%                 the win
  // At short n the fold is launch-bound and this kernel's one-CTA-per-SM shape loses to cuBLAS's
  // tiling. Below the cutoff keep the GEMM. The cutoff lives here rather than in pairtrack.cuh so
  // that changing it is a 5-second rebuild of this unit instead of a 29-minute rebuild of all 23.
  if (p.n < 256) return false;
  // Latch regression hook (KITE, issue 5 #8111893007), debug only: LF_GOUT_SKIP_ROW=k bypasses the
  // k-th row pass entirely, before either counter, while leaving both neighbouring column passes
  // eligible. A correct latch then loses exactly the one column plane that followed it: at 600
  // tokens, 799 arms and 287,640,000 rows compared instead of 800 and 288,000,000.
#if LF_GIN_MOMENTS_DEBUG
  static const int skipRow = getenv("LF_GOUT_SKIP_ROW") ? atoi(getenv("LF_GOUT_SKIP_ROW")) : 0;
  if (skipRow && p.rowPass) { static int rowSeen = 0; if (++rowSeen == skipRow) return false; }
#endif
  // The moment sink (WARP, issue 5 #8106710556): one n x n float2 plane that the producing
  // goutw90K writes and the consuming ginw90ManyK reads. The CALLER owns it now - pairtrack takes
  // it from the named scratch arena, which is fatal on failure - so there is no path where a
  // short allocation silently turns the reader off and moves the summation order.
  Params pw = p;
  lf_stats::SINK = pw.stats;
  // WHOLE PLANE ONLY, and decided ONCE per pass before any launch, not per chunk
  // (PLUMB, issue 5 #8109424830). gp.tiles = (prs / n) * tilesRow, so the pass is one unchunked
  // plane exactly when tiles == n * tilesRow. There is then no schedule under which half a plane
  // carries moments. ARMED is cleared here and set only where a stats kernel actually launches.
  // Mode 1 arms the ROW pass only -- p.rowPass, not !p.tr. Mode 2 keeps both directions as a
  // diagnostic; it writes 800 column planes at 600 tokens that no consumer ever reads.
  const bool wholePlane = p.tiles == p.n * p.tilesRow;
  const bool armStats = pw.stats && wholePlane && (LF_GIN_MOMENTS_BOTH || p.rowPass);
  lf_stats::ARMED = false; lf_stats::ARMED_N = 0;
  // Counted on WIDTH, not on pointer presence (KITE, issue 5 #8113966027). Now that the caller
  // only requests a sink on a pass that can publish, `pw.stats` is null on the chunked and
  // column passes -- so counting on it would stop counting exactly the passes the coverage
  // diagnostic exists to see, and a run that never armed would look like a run that never ran.
  // ginmoments::at(C) is the same predicate the caller gates the request on, minus the two
  // per-pass conditions, so PASSES/WHOLE keep their old meaning: at 600 tokens, 1600/1600 with
  // 800 arms, and 1599/1599 with 799 under LF_GOUT_SKIP_ROW.
  if (ginmoments::at(C)) { lf_stats::armDump(); ++lf_stats::PASSES; if (wholePlane) ++lf_stats::WHOLE; }
  // ONE table (KITE, issue 5 #8110975868). `go` forwards the SAME nine shape constants to either
  // the stats twin or the shipped kernel, with if constexpr restricting the twin to the widths
  // whose consumer can read moments. There is no second shape list, so the two cannot drift -- an
  // earlier version kept a mirror table and LF_GOUTW_RING320 had already moved the live 320 arm
  // out from under it. A width without a stats twin simply launches the shipped kernel with ARMED
  // left clear, so a stale sink can never be read.
  auto go = [&](auto cc, auto ww, auto rr, auto ss, auto wr, auto wb, auto kp, auto bo, auto nd) {
    constexpr int CV = decltype(cc)::value, WV = decltype(ww)::value;
    constexpr int RGV = decltype(rr)::value, STGV = decltype(ss)::value, WBV = decltype(wb)::value;
    constexpr int KPV = decltype(kp)::value;
    constexpr bool WRV = decltype(wr)::value, BOV = decltype(bo)::value, NDV = decltype(nd)::value;
    using L = LayW<__nv_fp8_e4m3, CV, WV, 64, RGV, STGV, WRV, WBV, KPV>;
    const unsigned grid = (unsigned)std::min((p.tiles + RGV - 1) / RGV, sms);
    // The moments are summed over the C channels the epilogue writes, so Wd does not enter; the
    // restriction is on the consumer, which reads them only in ginw90ManyK at 256 and 320.
    constexpr bool STATS_OK = ginmoments::at(CV);
    if constexpr (STATS_OK) {
      if (armStats) {
        static LF_TLS bool as = false;
        lf_tu::setSmemOnce((goutw90K<__nv_fp8_e4m3, CV, WV, 64, RGV, STGV, WRV, WBV, KPV, BOV, NDV, true>), as, (size_t)L::SMEM, "goutw90::goutw90K<e4m3,stats>");
        goutw90K<__nv_fp8_e4m3, CV, WV, 64, RGV, STGV, WRV, WBV, KPV, BOV, NDV, true>
            <<<grid, L::NTHR, L::SMEM, stream>>>(pw);
        lf_stats::ARMED = true; lf_stats::ARMED_N = p.n; ++lf_stats::ARMS;
        return true;
      }
    }
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce((goutw90K<__nv_fp8_e4m3, CV, WV, 64, RGV, STGV, WRV, WBV, KPV, BOV, NDV>), a, (size_t)L::SMEM, "goutw90::goutw90K<e4m3>");
    goutw90K<__nv_fp8_e4m3, CV, WV, 64, RGV, STGV, WRV, WBV, KPV, BOV, NDV>
        <<<grid, L::NTHR, L::SMEM, stream>>>(pw);
    return true;
  };
  // Wd = heads * D, so a pair width of 256 can arrive with Wd 128/256/384/512 depending on the head
  // count. The first wired build accepted only Wd == C and the kernel never fired, so cover the
  // plausible set; each shape's RG is solved from the LayW budget and validated in test_goutw90x.cu
  // before it ships. An unlisted width still returns false and keeps cuBLAS.
  #define GOUTW_CASE_N(CC, WW, RGV, STGV, WRV, WBV, KPV, BOV, NDV) \
    if (C == (CC) && Wd == (WW)) return go(std::integral_constant<int, CC>{}, std::integral_constant<int, WW>{}, \
                                           std::integral_constant<int, RGV>{}, std::integral_constant<int, STGV>{}, \
                                           std::integral_constant<bool, WRV>{}, std::integral_constant<int, WBV>{}, \
                                           std::integral_constant<int, KPV>{}, std::integral_constant<bool, BOV>{}, \
                                           std::integral_constant<bool, NDV>{});
  #define GOUTW_CASE_S(CC, WW, RGV, STGV, WRV, WBV, KPV, BOV) GOUTW_CASE_N(CC, WW, RGV, STGV, WRV, WBV, KPV, BOV, false)
  #define GOUTW_CASE_B(CC, WW, RGV, STGV, WRV, WBV) GOUTW_CASE_S(CC, WW, RGV, STGV, WRV, WBV, 1, false)
  #define GOUTW_CASE(CC, WW, RGV, STGV, WRV) GOUTW_CASE_B(CC, WW, RGV, STGV, WRV, 0)
  GOUTW_CASE(128, 128, 3, 2, true)
  GOUTW_CASE(256, 256, 5, 1, true)
  GOUTW_CASE(256, 128, 5, 1, true)
  GOUTW_CASE(256, 384, 3, 1, true)
  GOUTW_CASE(256, 512, 2, 1, true)
  GOUTW_CASE(384, 384, 2, 1, true)
  // Mol-1 (448) and OpenDDE (512) with the weight column-blocked: resident weight is C*Wd and runs
  // out above 384, blocked weight is 128*Wd and does not. 448 pads to 512x512, which is 117,784 B
  // at RG=1; RG=2 would be 232,488, forty bytes over the 232,448 budget, so this is four warps/SM
  // until the weight block is shared across warpgroups rather than held one a warpgroup.
  // Mol-1 runs MOST of its pairformer at 320, not 448 (profile at 600 tokens: ginw90K256<320> 1600
  // launches against <448> 175), and the 461 ms cuBLAS GEMM left after wiring 448 is this width.
  // 320 = 2*128 + 64 pads to 384 the same way 448 pads to 512 - the earlier "needs a 64-wide tail
  // block, real work" note predates the TMA padding result and was wrong. Resident at RG=2: 231,960 B.
  // 320 takes the SHARED weight block, not the resident one. Resident is RG=2 - 231,960 B, 488
  // bytes under the budget - and measures at best parity. One 128-column block shared by the CTA
  // is 215,600 B, which fits RG=4: sixteen warps per SM instead of eight. Measured, Mol-1,
  // --fp8 --approx, H100 SXM, 1,600 calls move at every length, profiles 1:1 launch matched:
  //
  //     n     cuBLAS      resident     shared
  //   400     (never fires - prs 160,000 is below this gate's 360,000 rows)
  //   600    405.89 ms       --       394.16 ms   -2.89%
  //   800    720.39 ms       --       683.11 ms   -5.17%
  //  1000   1131.05 ms   1139.52 ms   1071.89 ms  -5.23%  (resident +0.75%)
  //
  // So shared is negative at every length the row gate admits, and no extra length threshold is
  // needed. Whole fold at n=1000, warm ABBA ctl/sh/sh/ctl, 3 folds an arm, fold 1 discarded:
  // 14501.53 -> 14473.65, -0.192%, against a measured 0.172% null floor, with every treated fold
  // faster than every control fold and within-arm spreads of 0.083% and 0.070%.
  // LF_GOUTW_WALK: the column blocks forward on one row tile and backward on the next, so that a tile opens on the block the last one
  // closed on, whose weight is still there: one load in three less at 320. Column blocks are independent outputs, so the bytes are the
  // same. GENIE, an H100, Mol-1, 1,600 calls: 1,070.4 -> 1,048.9 ms at 1,000 tokens (-2.0%), 681.3 -> 673.2 at 800 (-1.2%).
  // LF_GOUTW_RING320: the block's three slabs a barrier each, so that the products start on the first, and every warpgroup multiplies.
  // The shared memory is the undivided block's (215,296 B). GENIE, KITE's sizes, an H100, Mol-1, 1,600 calls, against cuBLAS:
  //   400 tokens 396.4 ms: undivided +3.5%, slabs +0.6%; 600, 978.2: -2.7%, -6.0%; 1,000, 2,633.6: -2.3%, -6.1%.
#if LF_GOUTW_RING320
  GOUTW_CASE_N(320, 320, 4, 1, false, 3, 3, false, true)
#else
  GOUTW_CASE_S(320, 320, 4, 1, false, 1, 1, LF_GOUTW_WALK)
#endif
  // LF_GOUTW448: 448 with its weight block in four slabs, a barrier each, so that the products start on the first; every warpgroup
  // multiplies, the ones with no rows too, or ptxas puts the products in line (C7520: 3.5% of the kernel). GENIE, 175 calls a fold:
  //   cuBLAS 170.5 ms at 1,000 tokens, 108.9 at 800; the undivided block 179.5, 118.3; the slabs 173.8, 114.4; and every group
  //   multiplying 159.5 to 160.4, 104.8 to 105.0. With the walk as well it gains less (166.3, 110.1): the branch round the refill
  //   brings C7520 back.
#if LF_GOUTW448
  GOUTW_CASE_N(448, 448, 3, 1, false, 4, 4, false, true)
#endif
  // 448 and 512 are OFF until the weight block is shared across warpgroups. Measured, paired
  // profiles with 1:1 launch matching, Mol-1, bench flags (175 calls at 448 in every arm):
  //   n=400   cuBLAS  26.64 ms -> goutw90  52.63 ms   +97.6%
  //   n=800   cuBLAS 108.87 ms -> goutw90 197.25 ms   +81.2%
  //   n=1200  cuBLAS 246.94 ms -> goutw90 429.48 ms   +73.9%
  // The 320 path converges to parity over the same sweep (+11.1%, +0.6%, +0.2%) because its
  // resident weight amortizes over more row tiles as n grows. 448 does not converge, so the cost
  // is not amortization: at RG=1/WRES=false it is 117,784 B of a 232,448 B budget and four warps
  // per SM, and no amount of row work fixes an occupancy ceiling. RG=2 resident is 232,488 B,
  // forty bytes over. Sharing the weight block across warpgroups instead of holding one per
  // warpgroup gives RG=2 at 166,952 B and RG=3 at 216,120 B (twelve warps/SM).
  //
  // That shared block was prototyped and measured, and it is NOT in this change, because it does
  // not earn its place yet. It is exact - a WBUF-buffered block staged once per output column
  // block, all RG warpgroups reading it, every goutw90K case in test_goutw90x.cu bit-identical to
  // the host reference including a deliberately dry trailing warpgroup - and it does lift 448 from
  // four warps/SM to twelve. Same paired profiles, same 175 calls at 448, RG=3:
  //   n=400   cuBLAS  26.78 ms -> goutw90  32.66 ms   +22.0%   (was +97.6% at RG=1)
  //   n=800   cuBLAS 108.89 ms -> goutw90 118.11 ms    +8.5%   (was +81.2%)
  //   n=1200  cuBLAS 246.16 ms -> goutw90 257.53 ms    +4.6%   (was +73.9%)
  // So the occupancy ceiling was real and the shared block removes it, but 448 is still short of
  // cuBLAS and still converging from above - it flattens near +4%, it does not cross zero. RG=2
  // is worse at every length (+32.6%, +19.4%, +14.1%), which is the occupancy story again.
  // The same build leaves the resident 320 path unchanged to within noise (+11.1%, +0.80%, +0.54%
  // against +10.8%, +0.8%, +0.2% measured separately), which is what says the two paths are
  // independent. Re-enable this line only against a measurement that crosses zero.
  // GOUTW_CASE(448, 448, 1, 1, false)
  //
  // 512 (OpenDDE-v2, IntelliFold-2). The RG=1 arm that used to sit commented out here was the
  // weak one the note above measured; this is the arm the ring produced instead, and it is the
  // 448 winner's shape at the next width: RG=3, the shared block split four ways with a slot per
  // stage, and the undivergent MMA.
  //
  // Chosen on two checks, not on symmetry with 448:
  //   exactness - exactE8<512, 512, 3, 1, false, 4, 4, false, true> is bit-exact against the
  //     integer host reference, including a dry trailing warpgroup, the transposed store and the
  //     end-of-launch parity a real launch finishes on.
  //   codegen - of the five 512 instantiations ptxas sees, the four with NDIV=0 or BOUS=1 are all
  //     flagged C7520 (wgmma serialized on a compiler-inserted WG.AR in a divergent path). THIS
  //     one is the only 512 arm that is not. Same split 448 showed: NDIV clears it, BOUS puts it
  //     back, and the two do not combine.
  //
  // OpenDDE-v2 on an H100 (GENIE, one MSA row): trunk level at 600 tokens, -0.28% at 1,000. Asked under LF_GOUTW_MORE.
  GOUTW_CASE_N(512, 512, 3, 1, false, 4, 4, false, true)
  #undef GOUTW_CASE
  #undef GOUTW_CASE_B
  #undef GOUTW_CASE_S
  #undef GOUTW_CASE_N
  return false;
}


// Why this one matters more than the projection it extends. The wide projection ALONE is at best
// parity - 320 measures +11.1% / +0.6% / +0.2% against cuBLAS at n = 400 / 800 / 1200, converging
// from above and not crossing zero. It earns its place only by carrying the transition with it,
// which is a whole pair read and a whole pair write that stop touching HBM. That is what is being
// measured here, and it is why no width goes on without its own fold measurement.
//
// Each shape below is the one proved bit-exact against BOTH probes (KITE zero-mean eps 0 and WARP
// nonzero-mean eps 3) at production scales, with the sigma-only and uInv=1 negative controls run
// against the same reference. Wd == C only: the probe sweep covers no other Wd, and an unproved
// shape must not reach a user's fold.
// Which C=320 ring depth to launch. Read once; 0 (the shipping layout) whenever LF_T320 is unset,
// so the default path cannot be changed by a typo in the environment.
//
// It must NOT fall back silently when the variable is set but unusable. Ring depth changes no
// arithmetic, so every arm of this experiment emits bit-identical output and the md5 column that
// proves the LF_FUSET arms differed proves NOTHING here. An env var that fails to propagate, or a
// typo like LF_T320=01, would then give four statistically identical arms and the tidy, wrong
// conclusion "depth does not help", with nothing anywhere saying so. A silent default is right for
// a user's fold and wrong for a measurement, so a set-but-unusable value says so on stderr.
static inline int t320Arm() {
  static const int v = [] {
    const char* s = getenv("LF_T320");
    if (!s) return 0;
    if (s[0] < '0' || s[0] > '3' || s[1] != 0) {
      fprintf(stderr, "goutw90: LF_T320='%s' is not 0..3; using arm 0 (the shipping ring)\n", s);
      return 0;
    }
    return s[0] - '0';
  }();
  return v;
}

bool tu_launchGoutwTransE8(const ParamsT& p, int C, int Wd, int sms, cudaStream_t stream) {
  if (p.n < 256) return false;          // same launch-bound floor as the projection
  auto go = [&](auto cc, auto ww, auto rr, auto ss, auto nn, auto wr, auto ta) {
    constexpr int CV = decltype(cc)::value, WV = decltype(ww)::value;
    constexpr int RGV = decltype(rr)::value, STGV = decltype(ss)::value, NSV = decltype(nn)::value;
    constexpr bool WRV = decltype(wr)::value, TAV = decltype(ta)::value;
    using L = LayWT<__nv_fp8_e4m3, CV, WV, 64, RGV, STGV, NSV, true, WRV, true, TAV>;
    // Say once, per process, which layout actually ran - read off the TEMPLATE, so it cannot
    // disagree with the kernel that launched. This is what makes a ring-depth measurement
    // auditable: the arms are bit-identical in output, so the run log is the only evidence that
    // the arm under test is the arm that ran.
    static LF_TLS bool said = false;
    if (!said) {
      said = true;
      fprintf(stderr, "goutw90: trans C=%d RG=%d NSLOT=%d TRA=%d SMEM=%d\n",
              CV, RGV, NSV, (int)TAV, (int)L::SMEM);
    }
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce((goutwTransK<__nv_fp8_e4m3, CV, WV, 64, RGV, STGV, NSV, 0, WRV, TAV>), a, (size_t)L::SMEM,
                       "goutw90::goutwTransK<e4m3>");
    goutwTransK<__nv_fp8_e4m3, CV, WV, 64, RGV, STGV, NSV, 0, WRV, TAV>
        <<<(unsigned)std::min((p.tiles + RGV - 1) / RGV, sms), L::NTHR, L::SMEM, stream>>>(p);
    return true;
  };
  #define GOUTWT_CASE(CC, WW, RGV, STGV, NSV, WRV, TAV) \
    if (C == (CC) && Wd == (WW)) return go(std::integral_constant<int, CC>{}, std::integral_constant<int, WW>{}, \
                                           std::integral_constant<int, RGV>{}, std::integral_constant<int, STGV>{}, \
                                           std::integral_constant<int, NSV>{}, std::integral_constant<bool, WRV>{}, \
                                       std::integral_constant<bool, TAV>{});
  GOUTWT_CASE(128, 128, 3, 1, 3, true,  false)    // SMEM 142,928  - the reference width, NBLK 1
  // 256 runs three warpgroups, not two, and pays for the third by aliasing the transition ring
  // into warpgroup 0's pair tile, which is dead for exactly the hidden loop (LayWT::TRA). The
  // resident output weight is unchanged, so this buys 8 -> 12 warps/SM for no extra L2 traffic;
  // the ring goes from three slots to two, which is the price.
  // RG=3 was MEASURED and is a disaster: +80.1% against stock at n=800 where RG=2 is +17.79%.
  // 384 threads cap the register file at 168/thread, the frame goes 696 -> 1672, and the spill
  // costs far more than the third warpgroup buys. Spill dominates warp count; see the thread.
  // The TRA aliasing itself is bit-exact and stays available - it is simply not what was wrong.
  // GENIE 2026-12-26: NSLOT = RG*KC = 4 with the ring aliased across BOTH dead pair tiles.
  // NSLOT*SLOT == RG*PT identically, so the ring costs nothing and lookahead becomes RG-1 = 1
  // WHOLE group at every width - where NSLOT=3 gave only 0.5 of a group at C=256 and 0 at 320.
  GOUTWT_CASE(256, 256, 2, 1, 4, true,  true)     // SMEM 170,072  - Protenix-2, NBLK 2, aliased ring
  // GENIE 2026-12-27: the 320 ring depth as RUNTIME arms off ONE binary, so an ABBA between them
  // carries no build difference at all. Arm 0 is the shipping layout and is the default, so a fold
  // with LF_T320 unset is byte-identical to one built without this block.
  //
  // Sizes are LayWT::SMEM read off directly, no GPU and no benchmark involved. Budget 232,448 B:
  //
  //   arm 0  NSLOT=3 TRA=false  179,800 B   0.00 groups of lookahead   <- shipping, the default
  //   arm 1  NSLOT=6 TRA=false  229,000 B   1.00 group    DEPTH alone
  //   arm 2  NSLOT=6 TRA=true   179,848 B   1.00 group    depth + ALIASING
  //   arm 3  NSLOT=8 TRA=true   212,648 B   1.67 groups   deeper still
  //
  // The arms are ordered so each comparison moves ONE thing. 1 against 0 is depth with the layout
  // fixed; 2 against 1 is aliasing at fixed depth; 3 against 2 is more depth. The obvious cheap
  // arm - 6/true, at 48 bytes over shipping - confounds the two, because TRA does not only move
  // bytes: it adds a barSync and an xBar arrive/wait before the epilogue even at RG1, and it moves
  // TR_O/W_O from 122,880/73,728 to 24,576/122,880 (KITE #8122011763, WARP #8122054275, who both
  // asked for 6/false as the control and were right).
  //
  // Zero lookahead is not a figure of speech. At 320 NBLK is 3 and NSLOT is 3, so every gate, up
  // and W2 group needs ALL of the ring and the producer can never run a group ahead (WARP
  // #8121410148; my own comment above already said "0 at 320" and I never acted on it).
  //
  // RG > 1 does not fit THIS layout - the cheapest legal RG=2 form is 253,592 B, 21,144 over. That
  // is a fact about the layout and not about the width, and I stated it too strongly as
  // "structurally single-warpgroup". WARP #8122054275 shows the way out: both math groups issue
  // the SAME three slab loads with identical coordinates, so one shared 49,152 B block per CTA
  // replaces two private copies at 98,304 B, which brings RG2/TRA=true to 204,440 B at 6 slots.
  // Upstream already has that mechanism in LayW's WBUF/WSHARE. Not wired here yet.
  if (C == 320 && Wd == 320) {
    switch (t320Arm()) {
      case 1: return go(std::integral_constant<int, 320>{}, std::integral_constant<int, 320>{},
                        std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{},
                        std::integral_constant<int, 6>{}, std::integral_constant<bool, false>{},
                        std::integral_constant<bool, false>{});
      case 2: return go(std::integral_constant<int, 320>{}, std::integral_constant<int, 320>{},
                        std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{},
                        std::integral_constant<int, 6>{}, std::integral_constant<bool, false>{},
                        std::integral_constant<bool, true>{});
      case 3: return go(std::integral_constant<int, 320>{}, std::integral_constant<int, 320>{},
                        std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{},
                        std::integral_constant<int, 8>{}, std::integral_constant<bool, false>{},
                        std::integral_constant<bool, true>{});
      default: break;
    }
  }
  GOUTWT_CASE(320, 320, 1, 1, 3, false, false)   // SMEM 179,784  - Mol-1, NBLK 3, padded CP 384, streamed ring
  // 448 and 512 are NBLK = 4: 256 accumulator floats a thread before ln8, act8 or addressing, over
  // the register file on its own. Not a missing case - a different kernel. See the static_assert
  // in goutwTransK.
  #undef GOUTWT_CASE
  return false;
}
}  // namespace goutw90
