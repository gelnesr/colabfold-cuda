#include <cstdio>
#include "src/ginw90_tu.cu"
// STAGE 2 feasibility, no GPU: the wide column projection's layout. Its ring NSL is ADAPTIVE -
// it takes whatever budget is left - so the stage-2 question is what depth survives once a row
// half is seated alongside it in one CTA.
template <int C, int NW>
static void many() {
  using M = ginw90::LayMany<C, NW>;
  printf("LayMany C=%-3d NW=%d | CP %3d ROWS %3d X %7d STG %6d NSL %d | SMEM %7d %s | spare %6d\n",
         C, NW, (int)M::CP, (int)M::ROWS, (int)M::X, (int)M::STG, (int)M::NSL,
         (int)M::SMEM, M::SMEM <= 232448 ? "FITS" : "OVER", 232448 - (int)M::SMEM);
}
int main() {
  printf("budget 232,448 B.  NSL = adaptive ring depth, capped at 6.\n\n");
  many<256,2>(); many<256,3>();
  many<320,2>(); many<320,3>();
  many<384,2>(); many<384,3>();
  many<448,2>(); many<448,3>();
  many<512,2>(); many<512,3>();
  return 0;
}
