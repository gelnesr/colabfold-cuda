#!/usr/bin/env bash
# Offline pure-CPU test for build.sh argument handling, CPU-only featurise mode, and rfd4p probe failure handling.
# Runs in an isolated temp directory with stubbed g++/nvcc (no GPU or CUDA toolkit required).
set -euo pipefail

BUILD_SH="${1:-$(cd "$(dirname "$0")/.." && pwd)/build.sh}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
tr -d '\r' < "$BUILD_SH" > "$TMP/clean_build.sh"
bash -n "$TMP/clean_build.sh"

make_sandbox() {
  local root="$1"
  mkdir -p "$root/cpp/featurise" "$root/cpp/rfd4p/featurise" "$root/cpp/rfd4p/src" "$root/bin"
  touch "$root/cpp/featurise/featurise.cpp" "$root/cpp/featurise/standalone.cpp" \
        "$root/cpp/featurise/a.h" "$root/cpp/featurise/a.inc" \
        "$root/cpp/rfd4p/featurise/featurise.cpp" "$root/cpp/rfd4p/featurise/a.h" \
        "$root/cpp/rfd4p/featurise/a.inc" "$root/cpp/rfd4p/featurise/assign-probe.cpp" \
        "$root/cpp/rfd4p/featurise/superpose-probe.cpp" \
        "$root/cpp/rfd4p/src/assign.h" "$root/cpp/rfd4p/src/superpose.h" \
        "$root/cpp/rfd4p/src/schedule.h" "$root/cpp/rfd4p/src/metrics_tags.h"
  # Redirect marker/log to the temp sandbox so we never touch /tmp/localfold-cuda-build*.
  sed "s|/tmp/localfold-cuda-build|$root/build-marker|g" "$TMP/clean_build.sh" > "$root/build.sh"
  chmod +x "$root/build.sh"
}

# 1. CPU-only `build.sh featurise` with no nvcc on PATH must succeed with zero nvcc errors on stderr.
SB1="$TMP/sb1"
make_sandbox "$SB1"
cat > "$SB1/bin/g++" <<'EOF'
#!/usr/bin/env bash
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi
done
[ -n "$out" ] && { : > "$out"; chmod +x "$out"; }
EOF
chmod +x "$SB1/bin/g++"
err1="$SB1/stderr.txt"
PATH="$SB1/bin:/usr/bin:/bin" bash "$SB1/build.sh" featurise 2>"$err1"
if grep -q "nvcc" "$err1"; then
  echo "FAIL: CPU-only build.sh featurise emitted nvcc error: $(cat "$err1")" >&2
  exit 1
fi

# 2. Failure compiling assign-probe.cpp must fail `build.sh featurise` rather than being swallowed.
SB2="$TMP/sb2"
make_sandbox "$SB2"
cat > "$SB2/bin/g++" <<'EOF'
#!/usr/bin/env bash
out=""
for arg in "$@"; do
  case "$arg" in *assign-probe.cpp) echo "simulated probe error" >&2; exit 1 ;; esac
done
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi
done
[ -n "$out" ] && { : > "$out"; chmod +x "$out"; }
EOF
chmod +x "$SB2/bin/g++"
if PATH="$SB2/bin:/usr/bin:/bin" bash "$SB2/build.sh" featurise >/dev/null 2>&1; then
  echo "FAIL: assign-probe compile failure was silently swallowed" >&2
  exit 1
fi

# 3. `--archs="75 80 "` (trailing space) and `--archs="75 90a"` must emit valid portable PTX targets.
SB3="$TMP/sb3"
make_sandbox "$SB3"
mkdir -p "$SB3/af3/src" "$SB3/ef2/src" "$SB3/cpp/af3/src" "$SB3/cpp/bioemu2/src" "$SB3/plm"
touch "$SB3/af3/src/af3.cu" "$SB3/af3/src/a.cuh" "$SB3/af3/src/a.h" \
      "$SB3/ef2/src/a.inc" "$SB3/ef2/src/triin90.cuh" "$SB3/ef2/src/pair90.cuh" "$SB3/ef2/src/atomffn90.cuh" \
      "$SB3/cpp/a.h" "$SB3/cpp/af3/src/a.cuh" "$SB3/cpp/bioemu2/src/a.h" "$SB3/plm/a.cuh"
cp "$SB1/bin/g++" "$SB3/bin/g++"
cat > "$SB3/bin/nvcc" <<'EOF'
#!/usr/bin/env bash
if [ "${1:-}" = "--version" ]; then
  echo "Cuda compilation tools, release 12.8, V12.8.0"
  exit 0
fi
echo "NVCC_ARGS: $*" >> "$(dirname "$0")/nvcc.log"
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi
done
[ -n "$out" ] && { : > "$out"; chmod +x "$out"; }
EOF
chmod +x "$SB3/bin/nvcc"

PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="75 80 " af3 >/dev/null 2>&1
if grep -q "compute_," "$SB3/bin/nvcc.log" || ! grep -q "arch=compute_80,code=compute_80" "$SB3/bin/nvcc.log"; then
  echo "FAIL: trailing space in --archs broke gencode: $(cat "$SB3/bin/nvcc.log")" >&2
  exit 1
fi

: > "$SB3/bin/nvcc.log"
rm -f "$SB3/cf-af3" "$SB3/cf-af3.arch"
PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="75 90a" af3 >/dev/null 2>&1
if grep -q "code=compute_90a" "$SB3/bin/nvcc.log" || ! grep -q "arch=compute_90,code=compute_90" "$SB3/bin/nvcc.log"; then
  echo "FAIL: --archs=75 90a emitted non-portable PTX: $(cat "$SB3/bin/nvcc.log")" >&2
  exit 1
fi

# 4. --incremental: per-object stamps must rebuild exactly the units an edit reaches, and nothing else.
#    The stub nvcc honours -MD, so the dependency list under test is the compiler's own, not a guess.
SB4="$TMP/sb4"
make_sandbox "$SB4"
mkdir -p "$SB4/af3/src" "$SB4/ef2/src" "$SB4/cpp/af3/src" "$SB4/cpp/bioemu2/src" "$SB4/plm"
printf '// shared\n'                                 > "$SB4/af3/src/shared.cuh"
printf '// only one\n'                               > "$SB4/af3/src/only_one.cuh"
printf '#include "shared.cuh"\n'                     > "$SB4/af3/src/af3.cu"
printf '#include "shared.cuh"\n#include "only_one.cuh"\n' > "$SB4/af3/src/tu_one.cu"
printf '#include "shared.cuh"\n'                     > "$SB4/af3/src/tu_two.cu"
touch "$SB4/af3/src/a.h" \
      "$SB4/ef2/src/a.inc" "$SB4/ef2/src/triin90.cuh" "$SB4/ef2/src/pair90.cuh" "$SB4/ef2/src/atomffn90.cuh" \
      "$SB4/cpp/a.h" "$SB4/cpp/af3/src/a.cuh" "$SB4/cpp/bioemu2/src/a.h" "$SB4/plm/a.cuh"
cp "$SB1/bin/g++" "$SB4/bin/g++"
cat > "$SB4/bin/nvcc" <<'EOF'
#!/usr/bin/env bash
if [ "${1:-}" = "--version" ]; then echo "Cuda compilation tools, release 12.8, V12.8.0"; exit 0; fi
echo "NVCC_ARGS: $*" >> "$(dirname "$0")/nvcc.log"
out=""; src=""; mf=""; a=("$@"); i=0
while [ $i -lt ${#a[@]} ]; do
  case "${a[$i]}" in
    -o)  i=$((i+1)); out="${a[$i]}" ;;
    -c)  i=$((i+1)); src="${a[$i]}" ;;
    -MF) i=$((i+1)); mf="${a[$i]}" ;;
  esac
  i=$((i+1))
done
# a compile the test asked to fail: no object, no depfile, nonzero status - as an interrupted one looks
if [ -n "${NVCC_STUB_FAIL:-}" ] && [ "$(basename "${src:-}")" = "$NVCC_STUB_FAIL" ]; then
  # a real compiler that fails partway has usually already created its -o file
  [ -n "$out" ] && printf 'partial\n' > "$out"
  echo "simulated compile failure" >&2; exit 1
fi
if [ -n "$mf" ] && [ -n "$src" ]; then
  { printf '%s : %s' "$out" "$src"
    d="$(dirname "$src")"
    sed -n 's/^#include "\([^"]*\)".*/\1/p' "$src" | while IFS= read -r h; do
      [ -f "$d/$h" ] && printf ' \\\n  %s' "$d/$h"
    done
    printf '\n'
  } > "$mf"
fi
[ -n "$out" ] && { printf 'obj %s\n' "$src" > "$out"; chmod +x "$out"; }
exit 0
EOF
chmod +x "$SB4/bin/nvcc"

run4() { : > "$SB4/bin/nvcc.log"; PATH="$SB4/bin:/usr/bin:/bin" bash "$SB4/build.sh" "$@" af3 >/dev/null 2>&1; }
ncomp() { grep -oE -- "-c [^ ]*$1 " "$SB4/bin/nvcc.log" | wc -l | tr -d ' '; }
want4() { # want4 <label> <af3.cu> <tu_one.cu> <tu_two.cu>
  local got="$(ncomp af3.cu)/$(ncomp tu_one.cu)/$(ncomp tu_two.cu)"
  [ "$got" = "$2/$3/$4" ] || { echo "FAIL: $1: compiled af3/tu_one/tu_two = $got, wanted $2/$3/$4" >&2; exit 1; }
}

run4 --incremental                      || { echo "FAIL: --incremental clean build failed" >&2; exit 1; }
want4 "clean --incremental build" 1 1 1
[ -f "$SB4/cf-af3.o" ] || { echo "FAIL: --incremental deleted the objects it must reuse" >&2; exit 1; }
# every object must carry a stamp, or nothing can ever be reused and the whole feature is inert.
# (this is what a depfile-target bug looks like from the outside: objects and depfiles, no stamps)
for o in "$SB4"/cf-af3*.o; do
  [ -f "$o.stamp" ] || { echo "FAIL: --incremental built $o with no $o.stamp, so nothing can be reused" >&2; exit 1; }
done

printf '// only one, edited\n' > "$SB4/af3/src/only_one.cuh"
run4 --incremental                      || { echo "FAIL: incremental rebuild failed" >&2; exit 1; }
want4 "edit to a header only tu_one includes" 0 1 0

printf '// shared, edited\n' > "$SB4/af3/src/shared.cuh"
run4 --incremental                      || { echo "FAIL: incremental rebuild failed" >&2; exit 1; }
want4 "edit to a header every unit includes" 1 1 1

run4 --incremental --define=LF_X=1      || { echo "FAIL: incremental build with a define failed" >&2; exit 1; }
want4 "a --define the sources did not change" 1 1 1

# a header ADDED beside the sources can shadow one reached through -I while every recorded dependency
# still hashes the same, so the directory listing is part of the stamp and this must rebuild (WARP's case)
printf '// new neighbour\n' > "$SB4/af3/src/zz_new.cuh"
run4 --incremental --define=LF_X=1      || { echo "FAIL: incremental build after adding a header failed" >&2; exit 1; }
want4 "a header added beside the sources" 1 1 1

# an interrupted or failed compile must leave no stamp that would validate its half-written object
printf '// shared, edited twice\n' > "$SB4/af3/src/shared.cuh"
: > "$SB4/bin/nvcc.log"
if NVCC_STUB_FAIL=tu_two.cu PATH="$SB4/bin:/usr/bin:/bin" bash "$SB4/build.sh" --incremental af3 >/dev/null 2>&1; then
  echo "FAIL: a failed compile did not fail the build" >&2; exit 1
fi
[ -f "$SB4/cf-af3.tu_two.o.stamp" ] && { echo "FAIL: a failed compile left a stamp behind" >&2; exit 1; }
[ -f "$SB4/cf-af3.tu_two.o.building" ] && { echo "FAIL: a failed compile left a partial object in place" >&2; exit 1; }
run4 --incremental                      || { echo "FAIL: rebuild after a failed compile failed" >&2; exit 1; }
want4 "retry after one unit failed" 0 0 1

# and the default is unchanged: a clean build every time, objects removed once they are linked
rm -f "$SB4"/cf-af3*.o "$SB4"/cf-af3*.o.d "$SB4"/cf-af3*.o.stamp "$SB4/cf-af3" "$SB4/cf-af3.arch"
run4                                    || { echo "FAIL: default build failed" >&2; exit 1; }
want4 "default build" 1 1 1
[ -f "$SB4/cf-af3.o" ] && { echo "FAIL: the default build kept its objects" >&2; exit 1; }
printf '// shared, edited three times\n' > "$SB4/af3/src/shared.cuh"
run4                                    || { echo "FAIL: default rebuild failed" >&2; exit 1; }
want4 "default rebuild after an edit" 1 1 1

echo "PASS test_build_sh"
