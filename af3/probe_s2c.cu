#include <cstdio>
#include "src/goutw90_tu.cu"
// STAGE 2 layout, every shipped width. CHECK=false so a shape that does NOT close still prints
// its size instead of refusing to compile - that is what a sizing probe is for.
template <int C, int RG, int WBUF, int KSP, int GN, bool GRA>
static void g() {
  using L = goutw90::LayWG<__nv_fp8_e4m3, C, C, 64, RG, 1, GN, false, WBUF, KSP, GRA, false>;
  printf("C=%-3d RG=%d GNSLOT=%d GRA=%d | row %6d + ring %5d = %7d %s | free %d paid %d | lookahead %d slots\n",
         C, RG, GN, (int)GRA, (int)L::B::SMEM, (int)L::GRES, (int)L::SMEM,
         L::SMEM <= 232448 ? "FITS" : "OVER", (int)L::FREE_SLOTS, (int)L::PAID_SLOTS, GN - 1);
}
int main() {
  printf("budget 232,448 B. PT == one 16,384 B slot at every width, so RG*STG tiles == RG slots.\n");
  printf("\n-- GRA=false: the ring paid for out of budget (what the margin alone affords) --\n");
  g<320,4,1,1,1,false>(); g<320,4,1,1,2,false>();
  printf("\n-- GRA=true: the ring aliased into the dead pair tiles --\n");
  g<320,4,1,1,4,true>(); g<320,4,1,1,5,true>(); g<320,4,1,1,6,true>();
  g<384,4,3,3,4,true>(); g<384,4,3,3,5,true>();
  g<448,3,4,4,3,true>(); g<448,3,4,4,4,true>();
  g<512,3,4,4,3,true>(); g<512,3,4,4,4,true>();
  g<256,4,1,1,4,true>();
  return 0;
}
