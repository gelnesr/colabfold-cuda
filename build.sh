#!/usr/bin/env bash
# Build the ports for this machine's GPU, and the featurisers beside them:
#
#   bash build.sh                              cf-af3, cf-af2 and cf-ef2
#   bash build.sh [af3] [plm] [af2] [ef2] [bioemu2] [rfd4p] [msap]   the ports named
#   bash build.sh featurise                    the featurisers alone (no GPU, no nvcc)
#
# The featurisers (cpp/featurise: host C++, a job JSON in and each port's input out, and the weight fetcher) are
# built first and always. Each port is compiled for the card nvidia-smi reports (sm_75 a T4, sm_89 an L4, sm_80 an
# A100), in parallel, each to a temporary file moved into place only when whole, so cf-<port> is either absent or a
# finished binary. A port already built for this card from these sources is left alone. While a build runs,
# /tmp/localfold-cuda-build holds this script's pid (LocalFold's Colab worker waits on it); the log is
# /tmp/localfold-cuda-build.log.
#
# For a binary that runs on other cards (no GPU needed to build):
#   --archs="75 80 86 89 90"                   compile for each of these, plus PTX of the last for newer cards
#                                              (100 and 120, Blackwell, need CUDA 12.8 or newer)
#   --rpath='$ORIGIN/../../nvidia/cublas/lib'   where the binaries look for cuBLAS (pip's nvidia-cublas-cu12)
#   --cuda-home=<toolkit dir>                  where CUPTI's header is looked for (default: the nvcc on the PATH's)
# A TEST build only: --define=NAME[=VALUE] (repeatable) compiles the ports with -DNAME[=VALUE] - the shared-scratch
# proof (af3/src/common.cuh, LF_SCRATCH_PROOF; dev/scratch_proof.py), never a shipped binary's.
# No environment variable is read: every setting is one of these flags.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# cpp/ is the submodule sokrypton/colabfold-cpp: a clone without --recursive (or a tarball made without
# git ls-files --recurse-submodules) has it empty
[ -f "$here/cpp/featurise/featurise.cpp" ] || { echo "cpp/ is empty: run  git submodule update --init  (it is sokrypton/colabfold-cpp)" >&2; exit 1; }
archs=""; rpath_dir=""; cuda_home=""; ports=(); defines=(); incremental=""
for a in "$@"; do
  case "$a" in
    --archs=?*) archs="${a#--archs=}" ;;
    --rpath=?*) rpath_dir="${a#--rpath=}" ;;
    --cuda-home=?*) cuda_home="${a#--cuda-home=}" ;;
    --define=?*) defines+=("-D${a#--define=}") ;;
    --incremental) incremental=1 ;;
    --*) echo "unknown flag $a (--archs=\"<cc> ...\", --rpath=<dir>, --cuda-home=<dir>, --define=NAME[=VALUE], --incremental)" >&2; exit 1 ;;
    *) ports+=("$a") ;;
  esac
done
arch_list=()
if [ -n "$archs" ]; then
  read -r -a arch_list <<< "$archs"
  [ ${#arch_list[@]} -gt 0 ] || { echo "--archs= takes compute capabilities like \"75 80 90\", not '$archs'" >&2; exit 1; }
  for a in "${arch_list[@]}"; do
    case "${a%a}" in *[!0-9]*|'') echo "--archs= takes compute capabilities like \"75 80 90\", not '$a'" >&2; exit 1 ;; esac
  done
fi
[ ${#ports[@]} -gt 0 ] || ports=(af3 af2 ef2)
for port in "${ports[@]}"; do      # (named before anything is forked: a typo must not leave half a build running)
  case "$port" in af3|af2|plm|ef2|msap|mfold|bioemu2|rfd4p|featurise) ;; *) echo "unknown port $port (af3, af2, plm, ef2, msap, mfold, bioemu2, rfd4p, featurise)" >&2; exit 1 ;; esac
done
cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')"
arch="sm_$cc"; [ "$cc" = 100 ] && arch=sm_100a   # (a B200: the arch-specific target, which carries the tcgen05 kernels)
[ "$cc" = 90 ] && arch=sm_90a     # (an H100/H200: the arch-specific target, which carries the wgmma kernels - ef2/src/triin90.cuh)
archflags="-arch=$arch"
# (an arch-specific target alone: -arch=sm_90a / sm_100a also runs the device front end a second time for plain compute_90 /
# compute_100 PTX - a newer card's JIT fallback, with every wgmma / tcgen05 kernel compiled out, which a build for this card
# never runs. On the Hopper merge of WARP that second pass was 720 s of the build's hour; nvcc --time, CUDA 12.8)
case "$arch" in *a) archflags="-gencode arch=compute_${arch#sm_},code=$arch" ;; esac
if [ ${#arch_list[@]} -gt 0 ]; then           # every listed card's SASS, and the newest's PTX for a card newer still
  # (90 as sm_90a: the wgmma kernels, and 100 as sm_100a: the B200's tcgen05 kernels, as a build on the card itself
  # takes them - a plain sm_100 compiled every __CUDA_ARCH_FEAT_SM100_ALL body out, and flash_tc5's probe sent a B200 to
  # the generic kernels; the PTX for newer cards below stays plain compute_<last>, which an arch-specific kernel is
  # never launched from)
  # (--threads 0 compiles the architectures in parallel; the LINK goes without it, because CUDA 13.0's parallel device
  # link of more than one object loses its own temp file: "nvlink fatal: Could not read file ..._dlink.reg.c")
  archflags="--threads 0"; arch_names=()
  for a in "${arch_list[@]}"; do
    t=$a; [ "$a" = 90 ] && t=90a; [ "$a" = 100 ] && t=100a
    archflags+=" -gencode arch=compute_$t,code=sm_$t"
    arch_names+=("sm_$a")
  done
  last_ptx="${arch_list[${#arch_list[@]}-1]%a}"
  archflags+=" -gencode arch=compute_${last_ptx},code=compute_${last_ptx}"
  arch="$(IFS=,; echo "${arch_names[*]}")"; cc="multi"
fi
# Native sm_90a emits only sm_90a SASS (skipping duplicate compute_90 PTX pass; use --archs=... for portable PTX).
if [ "$arch" = sm_90a ] && [ ${#arch_list[@]} -eq 0 ]; then
  archflags="-gencode arch=compute_90a,code=sm_90a"
fi
# nvcc's own optimiser in one piece: with --split-compile 0 it is cut in as many as the machine has cores, and the same source
# gives other machine code on another machine (a B200, OpenDDE at 1,000 tokens: 3% slower from 8 pieces than from 1 or 96)
nvccsplit=1
compileflags="$archflags"
rpath=(); [ -z "$rpath_dir" ] || rpath=(-Xlinker -rpath -Xlinker "$rpath_dir")
# CUPTI's header (af3/src/profile.cuh; the library itself is loaded only for --profile): NVIDIA's runfile and .deb
# toolkits put it in <cuda>/extras/CUPTI/include, which nvcc does not search; a conda toolkit has it in include/.
cupti=(); nvcc_bin="$(command -v nvcc 2>/dev/null || true)"
# ptxas on its own threads (nvcc's --split-compile is the NVVM optimiser's alone): the same SASS, kernel for kernel - 332 MB
# of sm_90a PTX in 2,847 kernels took 560 s on one thread and 112 s on 30 (CUDA 12.8). ptxas is asked, since 12.6's lacks it
# (its help read whole: `| grep -q` closes the pipe on it, which pipefail reads as no)
ptxsplit=(); [ -n "$nvcc_bin" ] && [[ "$("$(dirname "$nvcc_bin")/ptxas" --help 2>&1)" == *--split-compile* ]] && ptxsplit=(-Xptxas --split-compile=0)
for root in "$cuda_home" "${nvcc_bin:+$(dirname "$(dirname "$nvcc_bin")")}"; do
  [ -n "$root" ] && [ -f "$root/extras/CUPTI/include/cupti.h" ] && { cupti=(-I"$root/extras/CUPTI/include"); break; }
done
command -v g++ >/dev/null || { echo "g++ not found: install a C++17 compiler (g++ 9 or newer)" >&2; exit 1; }
marker=/tmp/localfold-cuda-build log=/tmp/localfold-cuda-build.log
echo $$ > "$marker"; trap 'rm -f "$marker"' EXIT
: > "$log"
pids=()
# the featurisers: ONE binary (cpp/featurise/featurise.cpp) linked as each tool's name (-ldl: zstd.h dlopens the
# decompressor, and before glibc 2.34 - the wheel's manylinux_2_28 - dlopen is libdl's, not libc's), rebuilt when any of its
# sources changed - g++, the host's only compiler need
fstamp="$(cat "$here"/cpp/featurise/*.h "$here"/cpp/featurise/*.inc "$here"/cpp/featurise/*.cpp | sha256sum | cut -c1-16)"
fbin="$here/cpp/featurise/featurise"
if [ ! -x "$fbin" ] || [ "$(cat "$fbin.stamp" 2>/dev/null)" != "$fstamp" ]; then
  ( g++ -std=c++17 -O2 -ffp-contract=off -pthread "$here/cpp/featurise/featurise.cpp" -ldl -o "$fbin.building" >> "$log" 2>&1 \
    && mv "$fbin.building" "$fbin" && echo "$fstamp" > "$fbin.stamp" && echo "built the featurisers" >> "$log" \
    || { echo "FAILED the featurisers" >> "$log"; exit 1; } ) &
  pids+=($!)
fi
# ...and the same code as an object each port links (cpp/featurise/standalone.cpp: `af3 --job=...` featurises in
# its own process), by the same g++ with the same flags - so a standalone fold reads the featuriser's own bytes
sobj="$here/cpp/featurise/standalone.o"
if [ ! -f "$sobj" ] || [ "$(cat "$sobj.stamp" 2>/dev/null)" != "$fstamp" ]; then
  rm -f "$sobj.stamp"
  ( g++ -std=c++17 -O2 -ffp-contract=off -pthread -c "$here/cpp/featurise/standalone.cpp" -o "$sobj.building" >> "$log" 2>&1 \
    && mv "$sobj.building" "$sobj" && echo "$fstamp" > "$sobj.stamp" \
    || { echo "FAILED the standalone object" >> "$log"; echo failed > "$sobj.stamp"; exit 1; } ) &
  pids+=($!)
fi
for name in af3-featurise af2-featurise ef2-featurise bioemu2-featurise resolve-templates chem-probe fetch-weights msa-search; do
  ln -sfn featurise "$here/cpp/featurise/$name"
done
# RFD4-Proteina's featuriser is its OWN binary, not a link to the one above: its pipeline shares
# nothing with AF3's - a contig and a selection language rather than a job of chains - and the only
# code the two have in common is jsmath and the JSON reader, which it includes.
rfbin="$here/cpp/rfd4p/featurise/rfd4p-featurise"
# The stamp hashes every source the featuriser is made of (globbed, so a new header cannot fall outside it). A stamp
# says the sources have not moved, not that this binary came from them: after compiling by hand, rm <binary>.stamp.
rfstamp="$(cat "$here"/cpp/rfd4p/featurise/*.cpp "$here"/cpp/rfd4p/featurise/*.h \
  "$here"/cpp/rfd4p/featurise/*.inc \
  "$here"/cpp/rfd4p/src/assign.h "$here"/cpp/rfd4p/src/superpose.h "$here"/cpp/rfd4p/src/schedule.h \
  "$here"/cpp/rfd4p/src/metrics_tags.h \
  "$here"/cpp/featurise/*.h \
  | sha256sum | cut -c1-16)"
rfobj="$here/cpp/rfd4p/featurise/featurise.o"
if [ ! -x "$rfbin" ] || [ ! -f "$rfobj" ] || [ "$(cat "$rfbin.stamp" 2>/dev/null)" != "$rfstamp" ]; then
  # ...and the same code as an object the fold links, by the same g++ with the same flags, so a
  # `--job` fold reads the featuriser's own bytes.
  # (and the assignment probe beside it, which the gate diffs against output.js's own solver)
  rm -f "$rfbin.stamp"
  ( g++ -std=c++17 -O2 "$here/cpp/rfd4p/featurise/assign-probe.cpp" \
      -o "$here/cpp/rfd4p/featurise/assign-probe" >> "$log" 2>&1 \
    && g++ -std=c++17 -O2 "$here/cpp/rfd4p/featurise/superpose-probe.cpp" \
      -o "$here/cpp/rfd4p/featurise/superpose-probe" >> "$log" 2>&1 \
    && g++ -std=c++17 -O2 -ffp-contract=off "$here/cpp/rfd4p/featurise/featurise.cpp" -ldl -o "$rfbin.building" \
      >> "$log" 2>&1 \
    && g++ -std=c++17 -O2 -ffp-contract=off -DRFD4P_FEATURISE_NO_MAIN \
         -c "$here/cpp/rfd4p/featurise/featurise.cpp" -o "$rfobj.building" \
         >> "$log" 2>&1 \
    && mv "$rfbin.building" "$rfbin" && mv "$rfobj.building" "$rfobj" && echo "$rfstamp" > "$rfbin.stamp" \
    && echo "built rfd4p-featurise" >> "$log" \
    || { echo "FAILED rfd4p-featurise" >> "$log"; echo failed > "$rfbin.stamp"; exit 1; } ) &
  pids+=($!)
fi
# (no GPU: the featurisers still build, the ports cannot)
if [ "${ports[*]}" = featurise ]; then
  status=0; for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || status=1; done
  [ $status = 0 ] || { echo "featuriser build failed - $log:" >&2; tail -20 "$log" >&2; }
  exit $status
fi
if [ -z "$cc" ]; then for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid"; done
  echo "no NVIDIA GPU (nvidia-smi says nothing) - to build for a card that is not here, name it: --archs=\"80\"" >&2; exit 1; fi
# every file a port's sources reach through #include "...", followed header by header (a quoted include is resolved
# beside the file that names it; one that resolves nowhere is a toolkit header and left out), one sorted path a line:
# the stamp below hashes these too, so a header another port's kernel pulls in (af3 including one of ef2/src's, say)
# rebuilds that port without being named in the lists below by hand
includes() {
  local -A seen=(); local todo=() f inc p
  for f in "$@"; do [ -f "$f" ] && todo+=("$(readlink -f "$f")"); done
  while [ ${#todo[@]} -gt 0 ]; do
    f="${todo[-1]}"; unset 'todo[-1]'
    [ -z "${seen[$f]+x}" ] || continue
    seen[$f]=1
    while IFS= read -r inc; do
      p="$(dirname "$f")/$inc"; [ -f "$p" ] && todo+=("$(readlink -f "$p")")
    done < <(sed -n 's/^[[:space:]]*#[[:space:]]*include[[:space:]]*"\([^"]*\)".*/\1/p' "$f")
  done
  printf '%s\n' "${!seen[@]}" | sort
}

# --- per-object stamps, opt-in with --incremental ------------------------------------------------
# The stamp above is one hash of every source in the tree, so touching any header recompiles all ~23
# units even though almost none of them include it. Measured here: a three-line edit to
# af3/src/pairtrack.cuh costs 1,753 s, of which flash90_4x4_tu.cu is ~20 minutes and depends on none
# of it. With --incremental each object instead carries its own stamp, built from:
#
#   * the exact compile command, so two --define variants in one tree never share an object;
#   * the compiler's own identity, so a toolkit change rebuilds;
#   * build.sh itself, so changing these rules rebuilds;
#   * the content of every file the COMPILER says it read (nvcc -MD), not what a grep guessed -
#     this is what catches headers reached through -I, which the quoted-include walk above misses
#     (cpp/relax/pipeline.h and lbfgs/lbfgs.cpp via -Icpp/relax);
#   * and a listing of each directory those files live in, because ADDING a nearer header changes
#     which file is resolved while every previously recorded dependency still hashes identically.
#
# A missing or unreadable depfile means rebuild. The object is written under a temporary name and
# renamed before its stamp is written, and the old stamp is removed first, so a compile that is
# interrupted or fails can never leave a stamp that validates a partial object.
# The outer per-binary stamp is unchanged and still decides whether the executable is relinked.
nvcc_id="$("$nvcc_bin" --version 2>/dev/null | tr '\n' ' ')"
self_id="$(sha256sum "$0" 2>/dev/null | cut -c1-32)"

objdeps() {                       # the files nvcc recorded, one a line
  local dep="$1"
  [ -r "$dep" ] || return 1
  # real nvcc writes "<target> : <dep> \" - with a space before the colon, so the target is its own
  # token and does NOT end in ':'. Drop everything up to the first colon instead of filtering tokens,
  # or the target ("<obj>.building", already renamed away by stamp time) is taken for a dependency and
  # every stamp fails the existence check.
  tr '\\\n' '  ' < "$dep" | sed -e 's|^[^:]*:||' | tr -s ' ' '\n' | sed -e '/^$/d' | sort -u
}

objstamp() {                      # objstamp <obj> <command string>  ->  stamp on stdout, or fail
  local obj="$1" cmd="$2" f d
  local -a deps
  mapfile -t deps < <(objdeps "$obj.d") || return 1
  [ ${#deps[@]} -gt 0 ] || return 1
  for f in "${deps[@]}"; do [ -f "$f" ] || return 1; done
  {
    printf 'CMD %s\nCC %s\nSELF %s\n' "$cmd" "$nvcc_id" "$self_id"
    for f in "${deps[@]}"; do printf '%s %s\n' "$(sha256sum "$f" | cut -d" " -f1)" "$f"; done
    printf '%s\n' "${deps[@]}" | sed 's|/[^/]*$||' | sort -u | while IFS= read -r d; do
      [ -d "$d" ] || continue
      printf 'DIR %s %s\n' "$d" "$(ls -1a "$d" | sort | sha256sum | cut -d" " -f1)"
    done
  } | sha256sum | cut -c1-32
}

# compile_obj <object> <source> <argv...>   - honours --incremental, always leaves a sound object
compile_obj() {
  local obj="$1" src="$2"; shift 2
  local cmd="$*"
  if [ -n "$incremental" ] && [ -f "$obj" ]; then
    local have want
    have="$(cat "$obj.stamp" 2>/dev/null || true)"
    want="$(objstamp "$obj" "$cmd" 2>/dev/null || true)"
    if [ -n "$want" ] && [ "$have" = "$want" ]; then
      echo "up to date: $obj" >> "$log"; return 0
    fi
  fi
  rm -f "$obj.stamp"
  "$@" -MD -MF "$obj.d.building" -c "$src" -o "$obj.building" >> "$log" 2>&1 \
    || { rm -f "$obj.building" "$obj.d.building"; return 1; }
  # A compiler that ignores -MD leaves no depfile; that is not a failure, it only means this object
  # can never be reused - so drop any older depfile rather than let it validate the new object.
  mv -f "$obj.d.building" "$obj.d" 2>/dev/null || rm -f "$obj.d"
  mv -f "$obj.building" "$obj" || return 1
  if [ -n "$incremental" ] && objstamp "$obj" "$cmd" > "$obj.stamp.building" 2>/dev/null; then
    mv -f "$obj.stamp.building" "$obj.stamp"
  else
    rm -f "$obj.stamp.building"
  fi
  return 0
}

building=(); ready=()
for port in "${ports[@]}"; do
  case "$port" in featurise) continue ;; af3|af2) fast=--use_fast_math ;; plm|ef2|msap|mfold|bioemu2|rfd4p) fast="" ;; *) echo "unknown port $port" >&2; exit 1 ;; esac
  # AF3 - the page's default model, so usually the first fold - at full priority and the others niced: a
  # Colab VM has two cores and three compiles, and the first fold waits only on its own port's binary
  prio=""; [ "$port" = af3 ] || prio="nice -n 10"
  out="$here/cf-$port"
  # (the stamp is the card AND the sources - every port includes af3/src's shared headers - so a
  # checkout that changed a kernel rebuilds rather than keep the last binary)
  # (and the weight walks in cpp/featurise, which af3 and af2 include)
  # (msap is built on ef2's kernels, so their headers are its sources too; it links no featuriser)
  # (bioemu2 is built on them too, and links the featuriser: `cf-bioemu2 --job=...`)
  # (the object a port links, and the stamp file that says it is the current one: the link waits
  # for that stamp, so a featuriser compiling beside it is never linked half-built or stale)
  extra=(); link=("$sobj"); linkstamp="$sobj.stamp"; linkwant="$fstamp"
  [ "$port" != plm ] || { extra=("$here"/ef2/src/*.cuh); link=(); }
  # AF3 includes ESMFold2's Hopper pair kernels via pairtrack.cuh and its atom FFN via atomffn90ln.cuh.
  [ "$port" != af3 ] || extra=("$here"/ef2/src/{triin90,pair90,atomffn90}.cuh)
  [ "$port" != msap ] || { extra=("$here"/ef2/src/*.cuh "$here"/ef2/src/fp8tri.cu); link=(); }
  # (mfold is Qwen3 on ef2's gemm and swiglu, so their headers are its sources too; it links no featuriser)
  [ "$port" != mfold ] || { extra=("$here"/ef2/src/*.cuh); link=(); }
  [ "$port" != bioemu2 ] || extra=("$here"/ef2/src/*.cuh "$here"/ef2/src/fp8tri.cu)
  [ "$port" != af2 ] || extra=("$here"/af3/src/flash90*.cu "$here"/af3/src/opmfused90_tu.cu "$here"/omm/relax/*.h "$here"/omm/relax/*.cuh "$here"/omm/relax/relax_lib.cu "$here"/cpp/relax/*.h "$here"/cpp/relax/*.inc "$here"/cpp/relax/lbfgs/*)
  # (rfd4p is built on ef2's ops and af3's flash, and links its OWN featuriser object -
  # cpp/rfd4p/featurise, whose pipeline shares nothing with AF3's - so `--job=<spec>` featurises
  # and folds in one process)
  # (its own featuriser's sources are in the stamp too, since cf-rfd4p links that object)
  # (and its .h headers in cpp/rfd4p - metrics.h, oracle.h, symmetry.h - which `src/*.cu*` does not match)
  [ "$port" != rfd4p ] || { extra=("$here"/ef2/src/*.cuh "$here"/cpp/rfd4p/src/*.h "$here"/cpp/rfd4p/featurise/*.cpp \
    "$here"/cpp/rfd4p/featurise/*.h "$here"/cpp/rfd4p/featurise/*.inc); \
    link=("$here/cpp/rfd4p/featurise/featurise.o"); linkstamp="$rfbin.stamp"; linkwant="$rfstamp"; }
  mapfile -t inc_files < <(includes "$here/$port"/src/*.cu ${extra[@]+"${extra[@]}"})
  stamp="$arch split$nvccsplit $rpath_dir ${cupti[*]+${cupti[*]}} ${defines[*]+${defines[*]}} $(cat "$here/$port"/src/*.cu* ${extra[@]+"${extra[@]}"} "$here"/ef2/src/*.inc "$here"/af3/src/*.cuh "$here"/af3/src/*.h "$here"/cpp/*.h "$here"/cpp/af3/src/*.cuh "$here"/cpp/bioemu2/src/*.h "$here"/plm/*.cuh "$here"/cpp/featurise/*.h "$here"/cpp/featurise/*.inc "$here"/cpp/featurise/*.cpp \
    ${inc_files[@]+"${inc_files[@]}"} | sha256sum | cut -c1-16)"
  if [ -x "$out" ] && [ "$(cat "$out.arch" 2>/dev/null)" = "$stamp" ]; then ready+=("./cf-$port"); continue; fi
  if [ -z "$nvcc_bin" ]; then for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid"; done
    echo "nvcc not found: install the CUDA toolkit (12.x or 13.x, with cuBLAS) and put its bin/ on PATH" >&2; exit 1; fi
  building+=("./cf-$port")
  # (-O1: nvcc's -O is the HOST code's level - the device code is optimised either way, its SASS byte-identical
  # - and host -O3 was 40% of AF3's compile for no measurable run time; -O0 costs a fold 7%)
  # (compiled to an object while standalone.o builds, then linked once it has)
  # (a port's other src/*.cu - af2's fp8pair.cu - compiled as units of their own and linked: a kernel's code depends on the
  # size of the unit it is compiled in, af2/src/fp8pair.cuh)
  others=(); for x in "$here/$port"/src/*.cu; do [ "$(basename "$x")" = "$port.cu" ] || others+=("$x"); done
  # (msap and bioemu2 run ef2's trunk, whose e4m3 triangle kernels are a unit of ef2's own - fp8tri.cu - linked in too)
  case "$port" in msap|bioemu2) others+=("$here/ef2/src/fp8tri.cu") ;; esac
  # (af2 links omm's relax - AlphaFold2's amber relax, cf-af2 --relax - as a unit of its own: the CUDA backend in
  # omm/relax, the shared code in cpp/relax, both on its include path)
  # (and af3's Hopper units: the grid attention's, which its triangle attention launches, and the fused outer product's)
  [ "$port" != af2 ] || others+=("$here/omm/relax/relax_lib.cu" "$here"/af3/src/flash90*.cu "$here"/af3/src/opmfused90_tu.cu)
  # (a port's units side by side, as many at once as the machine has cores: AF3's Hopper kernels are twenty of them, each
  # empty for another card)
  objs=(); for x in ${others[@]+"${others[@]}"}; do objs+=("$out.$(basename "$x" .cu).o"); done
  ( cd "$here/$port" && {
      subpids=(); cores=$(nproc 2>/dev/null || echo 2)
      compile_obj "$out.o" "src/$port.cu" $prio nvcc -O1 -std=c++17 $archflags ${ptxsplit[@]+"${ptxsplit[@]}"} \
        --split-compile $nvccsplit --default-stream per-thread $fast ${cupti[@]+"${cupti[@]}"} \
        ${defines[@]+"${defines[@]}"} & subpids+=($!)
      for x in ${others[@]+"${others[@]}"}; do
        while [ "$(jobs -rp | wc -l)" -ge "$cores" ]; do sleep 0.2; done
        inc=(); [ "$(basename "$x")" != relax_lib.cu ] || inc=(-I"$here/omm/relax" -I"$here/cpp/relax")
        # (their shared state a thread's own, as cf-af2 has it for --multi: af2.cu's LF_TLS)
        case "$port:$x" in af2:*/af3/src/*) inc=(-DLF_TLS=thread_local) ;; esac
        compile_obj "$out.$(basename "$x" .cu).o" "$x" $prio nvcc -O1 -std=c++17 $archflags \
          ${ptxsplit[@]+"${ptxsplit[@]}"} --split-compile $nvccsplit --default-stream per-thread $fast \
          ${cupti[@]+"${cupti[@]}"} ${defines[@]+"${defines[@]}"} ${inc[@]+"${inc[@]}"} & subpids+=($!)
      done
      subok=0; for sp in "${subpids[@]}"; do wait "$sp" || subok=1; done; [ $subok = 0 ]
    } \
    && until [ ${#link[@]} = 0 ] || [ "$(cat "$linkstamp" 2>/dev/null)" = "$linkwant" ]; do
         [ "$(cat "$linkstamp" 2>/dev/null)" != failed ] || { echo "FAILED $port: no featuriser object" >> "$log"; exit 1; }
         grep -q "FAILED rfd4p-featurise" "$log" 2>/dev/null && [ "$port" = rfd4p ] && { echo "FAILED $port: no featuriser object" >> "$log"; exit 1; }
         sleep 1; done \
    && nvcc ${archflags/--threads 0/} "$out.o" ${objs[@]+"${objs[@]}"} ${link[@]+"${link[@]}"} -lcublas -lcublasLt -ldl ${rpath[@]+"${rpath[@]}"} -o "$out.building" >> "$log" 2>&1 \
    && { [ -n "$incremental" ] || rm -f "$out.o" "$out".*.o "$out".o.d "$out".*.o.d "$out".o.stamp "$out".*.o.stamp; } \
    && mv "$out.building" "$out" && echo "$stamp" > "$out.arch" && echo "built $port for $arch" >> "$log" \
    || { echo "FAILED $port for $arch" >> "$log"; exit 1; } ) &
  pids+=($!)
done
[ ${#building[@]} = 0 ] || echo "compiling ${building[*]} for $arch - a few minutes (log: $log)"
status=0
for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || status=1; done
[ $status = 0 ] || { echo "native build failed - $log:" >&2; tail -20 "$log" >&2; exit 1; }
[ ${#building[@]} = 0 ] || echo "built ${building[*]}"
[ ${#ready[@]} = 0 ] || echo "up to date: ${ready[*]}"
exit 0
