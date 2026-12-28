#!/usr/bin/env bash
# Build the ports for this machine's GPU, and the featurisers beside them:
#
#   bash build.sh                              cf-af3, cf-af2 and cf-ef2
#   bash build.sh [af3] [plm] [af2] [ef2] [bioemu2] [rfd4p] [msap]   the ports named
#   bash build.sh featurise                    the featurisers alone (no GPU, no nvcc)
#
# The featurisers (cpp/featurise: host C++, a job JSON in and each port's input out, and the weight fetcher) are
# built first and always. Each port is compiled for CUDA device zero (sm_75 a T4, sm_89 an L4, sm_80 an
# A100), in parallel, each to a temporary file moved into place only when whole, so cf-<port> is either absent or a
# finished binary. A port already built for this card from these sources is left alone. While a build runs,
# build.pid beside this script holds its pid (and /tmp/localfold-cuda-build, for LocalFold's Colab worker, which waits
# on it); the log is build.log there.
#
# For a binary that runs on other cards (no GPU needed to build):
#   --archs="75 80 86 89 90"                   compile for each of these, plus PTX of the last for newer cards
#                                              (100 and 120, Blackwell, need CUDA 12.8 or newer)
#   --rpath='$ORIGIN/../../nvidia/cublas/lib'   where the binaries look for cuBLAS (pip's nvidia-cublas-cu12)
#   --cuda-home=<toolkit dir>                  where to look for CUPTI headers and the static runtime (default: nvcc on PATH)
# A TEST build only: --define=NAME[=VALUE] (repeatable) compiles the ports with -DNAME[=VALUE] - the shared-scratch
# proof (af3/src/common.cuh, LF_SCRATCH_PROOF; dev/scratch_proof.py), never a shipped binary's.
# --incremental keeps CUDA objects for local edits. Recheck includes and relink on every invocation.
# Keep the toolchain and build environment fixed. Use a fresh build after changing system headers,
# conditional header availability or compilers. Do not edit sources or run two builds concurrently.
# Rebuilding after an edit takes much less than the first build (dev/README.md, "Building quickly"):
#   one checkout:                bash build.sh af3 --incremental       every time, from the first build on
#   copied trees, flag sweeps:   source dev/fastcc/setup.sh <cache>    once in a clean shell, then bash build.sh af3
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
# (a port named twice is built once: two builds of one port at a time would share their objects)
named=(${ports[@]+"${ports[@]}"}); ports=()
for a in ${named[@]+"${named[@]}"}; do case " ${ports[*]-} " in *" $a "*) ;; *) ports+=("$a") ;; esac; done
arch_list=()
if [ -n "$archs" ]; then
  read -r -a arch_list <<< "${archs//$'\n'/ }"
  [ ${#arch_list[@]} -gt 0 ] || { echo "--archs= takes compute capabilities like \"75 80 90\", not '$archs'" >&2; exit 1; }
  for a in "${arch_list[@]}"; do
    case "${a%a}" in *[!0-9]*|'') echo "--archs= takes compute capabilities like \"75 80 90\", not '$a'" >&2; exit 1 ;; esac
  done
fi
[ ${#ports[@]} -gt 0 ] || ports=(af3 af2 ef2)
for port in "${ports[@]}"; do      # (named before anything is forked: a typo must not leave half a build running)
  case "$port" in af3|af2|plm|ef2|msap|mfold|bioemu2|rfd4p|featurise) ;; *) echo "unknown port $port (af3, af2, plm, ef2, msap, mfold, bioemu2, rfd4p, featurise)" >&2; exit 1 ;; esac
done
nvcc_bin="$(command -v nvcc 2>/dev/null || true)"
nvcc_real="${nvcc_bin:+$(readlink -f "$nvcc_bin")}"
roots=("$cuda_home" "${nvcc_real:+$(dirname "$(dirname "$nvcc_real")")}" "${nvcc_bin:+$(dirname "$(dirname "$nvcc_bin")")}")
# nvidia-smi can list an entirely different card first. Only on machines with
# several compute capabilities ask the CUDA driver, which knows the visibility
# mask, UUIDs, MIG instances and device order. Never initialise CUDA for --archs.
device_zero_cc() (
  d="$(mktemp -d "$here/.cuda-device.XXXXXXXX")" || exit 1
  trap 'rm -f -- "$d/probe"; rmdir -- "$d"' EXIT
  inc=()
  for root in "${roots[@]}"; do
    [ -n "$root" ] && [ -f "$root/include/cuda.h" ] && { inc=(-I"$root/include"); break; }
  done
  g++ -std=c++17 ${inc[@]+"${inc[@]}"} "$here/dev/cuda_device0.cpp" -ldl -o "$d/probe" && "$d/probe"
)
cc=""
if [ ${#arch_list[@]} -eq 0 ] && [ "${ports[*]}" != featurise ]; then
  caps="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d '[:blank:]\r' | sort -u)" || caps=""
  if [[ "$caps" =~ ^([0-9]+)\.([0-9])$ ]]; then
    cc="${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
  elif [ -n "$caps" ]; then
    if ! cc="$(device_zero_cc)" || ! [[ "$cc" =~ ^[0-9]{2,}$ ]]; then
      echo 'cannot determine CUDA device zero on a mixed host. Choose targets with --archs="89 90", for example.' >&2
      exit 1
    fi
  fi
fi
arch="sm_$cc"; [ "$cc" = 100 ] && arch=sm_100a   # (a B200: the arch-specific target, which carries the tcgen05 kernels)
[ "$cc" = 120 ] && arch=sm_120a   # (an RTX 50 or RTX PRO Blackwell: the MXFP8 kernels, af3/src/mx8diff12_tu.cu)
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
    t=$a; [ "$a" = 90 ] && t=90a; [ "$a" = 100 ] && t=100a; [ "$a" = 120 ] && t=120a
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
rpath=(); [ -z "$rpath_dir" ] || rpath=(-Xlinker -rpath -Xlinker "$rpath_dir")
# CUPTI's header (af3/src/profile.cuh; the library itself is loaded only for --profile): NVIDIA's runfile and .deb
# toolkits put it in <cuda>/extras/CUPTI/include, which nvcc does not search; a conda toolkit has it in include/.
cupti=()
# Keep nvcc's optimiser in one piece by using its default. Driver --split-compile 0 can give
# different code on different machines. Explicit --split-compile 1 also reaches ptxas in CUDA 13.0
# and overrides the assembler's own --split-compile=0 below.
# ptxas on its own threads: the same SASS, kernel for kernel - 332 MB
# of sm_90a PTX in 2,847 kernels took 560 s on one thread and 112 s on 30 (CUDA 12.8). ptxas is asked, since 12.6's lacks it
# (its help read whole: `| grep -q` closes the pipe on it, which pipefail reads as no)
ptx_threads=(-Xptxas --split-compile=0)
ptxsplit=(); [ -n "$nvcc_bin" ] && [[ "$("$(dirname "$nvcc_bin")/ptxas" --help 2>&1)" == *--split-compile* ]] && ptxsplit=("${ptx_threads[@]}")
for root in "${roots[@]}"; do
  [ -n "$root" ] && [ -f "$root/extras/CUPTI/include/cupti.h" ] && { cupti=(-I"$(cd "$root/extras/CUPTI/include" && pwd -P)"); break; }
done
# Direct host linking for non-RDC builds: every TU in build.sh is compiled with plain -c (not -dc / -rdc=true),
# so each .o already carries its own final .nv_fatbin. Calling nvcc as the final linker still runs nvlink over all
# objects only to emit an empty _dlink.cubin (taking minutes on multi-TU builds like cf-af3). When libcudart_static.a
# is located under the selected CUDA toolkit and no NVCC compiler/flag override is active, link directly with g++;
# otherwise fall back to nvcc.
cuda_link_libs=()
# An explicit --cuda-home still identifies the linked runtime without nvcc on PATH.
if [ -n "$nvcc_bin$cuda_home" ] && [ -z "${NVCC_CCBIN+x}" ] \
   && [ -z "${NVCC_PREPEND_FLAGS-}" ] && [ -z "${NVCC_APPEND_FLAGS-}" ]; then
  arch_dir="$(uname -m)-linux"
  for root in "${roots[@]}"; do
    [ -n "$root" ] || continue
    subs=("lib64" "targets/$arch_dir/lib"); [ "$(uname -m)" != aarch64 ] || subs+=("targets/sbsa-linux/lib")
    for sub in "${subs[@]}" "lib"; do
      if [ -f "$root/$sub/libcudart_static.a" ]; then
        cuda_link_libs=(-L"$(cd "$root/$sub" && pwd -P)")
        break 2
      fi
    done
  done
  if [ ${#cuda_link_libs[@]} -eq 0 ] && [[ "$nvcc_real" == /usr/bin/* ]] \
     && [ -f "/usr/lib/$(uname -m)-linux-gnu/libcudart_static.a" ]; then
    cuda_link_libs=(-L"/usr/lib/$(uname -m)-linux-gnu")
  fi
fi
command -v g++ >/dev/null || { echo "g++ not found: install a C++17 compiler (g++ 9 or newer)" >&2; exit 1; }
missing_nvcc() {
  echo "nvcc not found: install the CUDA toolkit (12.x or 13.x, with cuBLAS) and put its bin/ on PATH" >&2
  exit 1
}
# Fail before starting the host compilers when a port must be built. A stamped
# executable may still be usable without nvcc: check its full stamp below.
if [ -n "$cc" ] && [ -z "$nvcc_bin" ]; then
  for port in "${ports[@]}"; do
    [ "$port" = featurise ] && continue
    [ -z "$incremental" ] && [ -x "$here/cf-$port" ] && [ -s "$here/cf-$port.arch" ] || missing_nvcc
  done
fi
# (beside the script, not in /tmp: under fixed names there, a log left by one user of a shared machine could not be
# written by the next, and two checkouts building at once shared one log)
marker="$here/build.pid" log="$here/build.log"
echo $$ > "$marker"
# (LocalFold's Colab worker still waits on the old name; best effort, and another user's file there is left alone)
oldmarker=/tmp/localfold-cuda-build
[ -L "$oldmarker" ] || { echo $$ > "$oldmarker"; } 2>/dev/null || true
trap 'rm -f "$marker"; [ "$(cat "$oldmarker" 2>/dev/null)" != $$ ] || rm -f "$oldmarker" 2>/dev/null || true' EXIT
: > "$log"
pids=()
# every file a port's sources reach through #include "...", followed header by header (a quoted include is resolved
# beside the file that names it; one that resolves nowhere is a toolkit header and left out), one sorted path a line:
# the stamps below hash these too, so a header another port's kernel pulls in (af3 including one of ef2/src's, say)
# rebuilds that port without being named in the lists below by hand
includes() {
  local -A seen=(); local todo=() batch=() dir base f inc p
  for f in "$@"; do [ -f "$f" ] && todo+=("$f"); done
  while [ ${#todo[@]} -gt 0 ]; do
    # Quoted includes from the same directory resolve against the same base.
    # Resolve that directory once and give sed a bounded batch of siblings.
    dir="${todo[-1]%/*}"; batch=()
    base="$(readlink -f "${dir:-/}")" || base="$dir"
    while [ ${#todo[@]} -gt 0 ] && [ "${todo[-1]%/*}" = "$dir" ] && [ ${#batch[@]} -lt 64 ]; do
      f="${todo[-1]}"; unset 'todo[-1]'
      f="${base%/}/${f##*/}"
      [ -z "${seen[$f]+x}" ] || continue
      seen[$f]=1; batch+=("$f")
    done
    [ ${#batch[@]} -gt 0 ] || continue
    while IFS= read -r inc || [ -n "$inc" ]; do
      p="$base/$inc"; [ -f "$p" ] && todo+=("$p")
    done < <(sed -n 's/^[[:space:]]*#[[:space:]]*include[[:space:]]*"\([^"]*\)".*/\1/p' "${batch[@]}")
  done
  printf '%s\n' "${!seen[@]}" | sort
}
# the featurisers: ONE binary (cpp/featurise/featurise.cpp) linked as each tool's name (-ldl: zstd.h dlopens the
# decompressor, and before glibc 2.34 - the wheel's manylinux_2_28 - dlopen is libdl's, not libc's), rebuilt when any of its
# sources changed - g++, the host's only compiler need
# (and every header those reach outside that folder: cpp/structure.h, rfd4p's cif.h)
# Walk from the translation units we compile. The same directories also hold standalone tests.
feat_src=("$here"/cpp/featurise/{featurise,standalone}.cpp)
mapfile -t host_files < <(includes "${feat_src[@]}")
# (--define reaches the featurisers too - a host switch such as LF_BOLTZ2_FORCE is read in cpp/featurise - so the
#  stamp carries the defines as the ports' does through $define_key, or a second build with other defines would keep
#  the first one's binary)
fstamp="$( { cat "$here"/cpp/featurise/*.h "$here"/cpp/featurise/*.inc "${feat_src[@]}" ${host_files[@]+"${host_files[@]}"}; printf '%s\0' ${defines[@]+"${defines[@]}"}; } | sha256sum | cut -c1-16)"
fbin="$here/cpp/featurise/featurise"
if [ ! -x "$fbin" ] || [ "$(cat "$fbin.stamp" 2>/dev/null)" != "$fstamp" ]; then
  ( g++ -std=c++17 -O2 -ffp-contract=off -pthread ${defines[@]+"${defines[@]}"} "$here/cpp/featurise/featurise.cpp" -ldl -o "$fbin.building" >> "$log" 2>&1 \
    && : > "$fbin.stamp" && mv "$fbin.building" "$fbin" && echo "$fstamp" > "$fbin.stamp" && echo "built the featurisers" >> "$log" \
    || { echo "FAILED the featurisers" >> "$log"; exit 1; } ) &
  pids+=($!)
fi
# ...and the same code as an object each port links (cpp/featurise/standalone.cpp: `af3 --job=...` featurises in
# its own process), by the same g++ with the same flags - so a standalone fold reads the featuriser's own bytes
sobj="$here/cpp/featurise/standalone.o"
spid=""
if [ ! -f "$sobj" ] || [ "$(cat "$sobj.stamp" 2>/dev/null)" != "$fstamp" ]; then
  rm -f "$sobj.stamp" || { wait; exit 1; }
  ( g++ -std=c++17 -O2 -ffp-contract=off -pthread ${defines[@]+"${defines[@]}"} -c "$here/cpp/featurise/standalone.cpp" -o "$sobj.building" >> "$log" 2>&1 \
    && mv "$sobj.building" "$sobj" && echo "$fstamp" > "$sobj.stamp" \
    || { echo "FAILED the standalone object" >> "$log"; echo failed > "$sobj.stamp"; exit 1; } ) &
  spid=$!; pids+=("$spid")
fi
for name in af3-featurise af2-featurise ef2-featurise bioemu2-featurise resolve-templates chem-probe fetch-weights msa-search; do
  ln -sfn featurise "$here/cpp/featurise/$name"
done
# RFD4-Proteina's featuriser is its OWN binary, not a link to the one above: its pipeline shares
# nothing with AF3's - a contig and a selection language rather than a job of chains - and the only
# code the two have in common is jsmath and the JSON reader, which it includes.
rfbin="$here/cpp/rfd4p/featurise/rfd4p-featurise"
# The stamp covers the featuriser, both probes and their headers. After compiling by hand, rm <binary>.stamp.
rf_src=("$here"/cpp/rfd4p/featurise/{featurise,assign-probe,superpose-probe}.cpp)
mapfile -t host_files < <(includes "${rf_src[@]}")
rfstamp="$(cat ${host_files[@]+"${host_files[@]}"} "${rf_src[@]}" "$here"/cpp/rfd4p/featurise/*.h \
  "$here"/cpp/rfd4p/featurise/*.inc \
  "$here"/cpp/rfd4p/src/assign.h "$here"/cpp/rfd4p/src/superpose.h "$here"/cpp/rfd4p/src/schedule.h \
  "$here"/cpp/rfd4p/src/metrics_tags.h \
  "$here"/cpp/featurise/*.h \
  | sha256sum | cut -c1-16)"
rfobj="$here/cpp/rfd4p/featurise/featurise.o"
rfpid=""
if [ ! -x "$rfbin" ] || [ ! -f "$rfobj" ] ||
   [ ! -x "$here/cpp/rfd4p/featurise/assign-probe" ] || [ ! -x "$here/cpp/rfd4p/featurise/superpose-probe" ] ||
   [ "$(cat "$rfbin.stamp" 2>/dev/null)" != "$rfstamp" ]; then
  # ...and the same code as an object the fold links, by the same g++ with the same flags, so a
  # `--job` fold reads the featuriser's own bytes.
  # (and the assignment probe beside it, which the gate diffs against output.js's own solver)
  rm -f "$rfbin.stamp" || { wait; exit 1; }
  ( g++ -std=c++17 -O2 "$here/cpp/rfd4p/featurise/assign-probe.cpp" \
      -o "$here/cpp/rfd4p/featurise/assign-probe" >> "$log" 2>&1 \
    && g++ -std=c++17 -O2 "$here/cpp/rfd4p/featurise/superpose-probe.cpp" \
      -o "$here/cpp/rfd4p/featurise/superpose-probe" >> "$log" 2>&1 \
    && g++ -std=c++17 -O2 -ffp-contract=off -pthread "$here/cpp/rfd4p/featurise/featurise.cpp" -ldl -o "$rfbin.building" \
      >> "$log" 2>&1 \
    && g++ -std=c++17 -O2 -ffp-contract=off -pthread -DRFD4P_FEATURISE_NO_MAIN \
         -c "$here/cpp/rfd4p/featurise/featurise.cpp" -o "$rfobj.building" \
         >> "$log" 2>&1 \
    && mv "$rfbin.building" "$rfbin" && mv "$rfobj.building" "$rfobj" && echo "$rfstamp" > "$rfbin.stamp" \
    && echo "built rfd4p-featurise" >> "$log" \
    || { echo "FAILED rfd4p-featurise" >> "$log"; echo failed > "$rfbin.stamp"; exit 1; } ) &
  rfpid=$!; pids+=("$rfpid")
fi
# (no GPU: the featurisers still build, the ports cannot)
if [ "${ports[*]}" = featurise ]; then
  status=0; for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || status=1; done
  [ $status = 0 ] || { echo "featuriser build failed - $log:" >&2; tail -20 "$log" >&2; }
  exit $status
fi
if [ -z "$cc" ]; then for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid"; done
  echo "no NVIDIA GPU (nvidia-smi says nothing) - to build for a card that is not here, name it: --archs=\"80\"" >&2; exit 1; fi


# Opt-in developer builds keep objects. The list of dependencies is an output of
# the current compiler, not a cache. In particular, adding a header earlier on
# CPATH can change the result while every file in the old list still matches.
if [ -n "$incremental" ] && [ -n "$nvcc_bin" ]; then
  # Hash the script contents without including the spelling of its invocation path.
  nvcc_id="$("$nvcc_bin" --version)" && self_id="$(sha256sum < "$0")" || { wait; exit 1; }
fi

objstamp() {
  local obj="$1" src="$2" dep="$3" text f found=""
  shift 3
  [ -s "$dep" ] && [ -s "$obj" ] || return 1
  # nvcc writes "target : src ...", including a space before the colon.
  # Fall back to compiling on an unknown format (including escaped paths).
  text="$(cat "$dep")" || return 1
  text=${text//$'\\\n'/ }
  [[ "$text" =~ ^qb-unit[[:space:]]*: && "$text" != *$'\n'* && "$text" != *\\* ]] || return 1
  local -a files
  read -r -a files <<< "${text#*:}" || return 1
  for f in "${files[@]}"; do
    [ -f "$f" ] || return 1
    [ "$src" -ef "$f" ] && found=1
  done
  [ -n "$found" ] || return 1
  {
    # nvcc can also get defines or host-compiler overrides from the environment without changing its dependency list.
    printf '%s\0' "$self_id" "$nvcc_bin" "$nvcc_id" "${NVCC_CCBIN+1}" "${NVCC_CCBIN-}" "${NVCC_PREPEND_FLAGS-}" "${NVCC_APPEND_FLAGS-}" "$src" "$@" &&
    sha256sum -- "$obj" "${files[@]}"
  } | sha256sum | cut -d' ' -f1
}

compile_obj() {
  local obj="$1" src="$2" dep="$1.d.building" sig
  shift 2
  if [ -z "$incremental" ]; then
    # Never validate a default build's output with an old incremental stamp.
    rm -f "$obj.stamp" && "$@" -c "$src" -o "$obj"
    return
  fi
  rm -f "$dep" "$obj.building" "$obj.stamp.building" || return 1
  if [ -s "$obj.stamp" ] && [ -s "$obj" ] &&
     "$@" -M "$src" -MT qb-unit -MF "$dep" &&
     sig="$(objstamp "$obj" "$src" "$dep" "$@")" && [ "$sig" = "$(cat "$obj.stamp")" ]; then
    rm -f "$dep" || return 1
    echo "up to date: $obj"
    return 0
  fi
  rm -f "$obj.stamp" "$dep" || return 1
  if ! "$@" -MD -MT qb-unit -MF "$dep" -c "$src" -o "$obj.building"; then
    rm -f "$obj.building" "$dep"
    return 1
  fi
  mv -f "$obj.building" "$obj" || return 1
  if sig="$(objstamp "$obj" "$src" "$dep" "$@")"; then
    printf '%s\n' "$sig" > "$obj.stamp.building" && mv -f "$obj.stamp.building" "$obj.stamp" || return 1
  else
    echo "Not caching $obj (no usable dependencies)"
  fi
  rm -f "$dep"
}


# Preserve argument boundaries. One quoted definition can contain spaces and -D.
define_key=""
if [ ${#defines[@]} -gt 0 ]; then
  define_key="$(printf '%s\0' "${defines[@]}" | sha256sum | cut -d' ' -f1)" || { wait; exit 1; }
fi
nvcc_env_key=""
if [ -n "${NVCC_CCBIN+x}" ] || [ -n "${NVCC_PREPEND_FLAGS-}" ] || [ -n "${NVCC_APPEND_FLAGS-}" ]; then
  nvcc_env_key="$(printf '%s\0' "${NVCC_CCBIN+1}" "${NVCC_CCBIN-}" "${NVCC_PREPEND_FLAGS-}" "${NVCC_APPEND_FLAGS-}" | sha256sum | cut -d' ' -f1)" || { wait; exit 1; }
fi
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
  extra=(); link=("$sobj"); linkstamp="$sobj.stamp"; linkwant="$fstamp"; linkpid="$spid"
  [ "$port" != plm ] || { extra=("$here"/ef2/src/*.cuh); link=(); }
  # AF3 includes ESMFold2's Hopper pair kernels via pairtrack.cuh and its atom FFN via atomffn90ln.cuh.
  [ "$port" != af3 ] || extra=("$here"/ef2/src/{triin90,pair90,atomffn90}.cuh)
  [ "$port" != msap ] || { extra=("$here"/ef2/src/*.cuh "$here"/ef2/src/fp8tri.cu); link=(); }
  # (mfold is Qwen3 on ef2's gemm and swiglu, so their headers are its sources too; it links no featuriser)
  [ "$port" != mfold ] || { extra=("$here"/ef2/src/*.cuh); link=(); }
  [ "$port" != bioemu2 ] || extra=("$here"/ef2/src/*.cuh "$here"/ef2/src/fp8tri.cu)
  [ "$port" != af2 ] || extra=("$here"/af3/src/flash90*.cu "$here"/af3/src/opmfused90_tu.cu "$here/af3/src/tout90_tu.cu" "$here/af3/src/gout90_tu.cu" "$here"/omm/relax/*.h "$here"/omm/relax/*.cuh "$here"/omm/relax/relax_lib.cu "$here"/cpp/relax/*.h "$here"/cpp/relax/*.inc "$here"/cpp/relax/lbfgs/*)
  # (rfd4p is built on ef2's ops and af3's flash, and links its OWN featuriser object -
  # cpp/rfd4p/featurise, whose pipeline shares nothing with AF3's - so `--job=<spec>` featurises
  # and folds in one process)
  # (its own featuriser's sources are in the stamp too, since cf-rfd4p links that object)
  # (and its .h headers in cpp/rfd4p - metrics.h, oracle.h, symmetry.h - which `src/*.cu*` does not match)
  [ "$port" != rfd4p ] || { extra=("$here"/ef2/src/*.cuh "$here"/cpp/rfd4p/src/*.h "${rf_src[@]}" \
    "$here"/cpp/rfd4p/featurise/*.h "$here"/cpp/rfd4p/featurise/*.inc); \
    link=("$here/cpp/rfd4p/featurise/featurise.o"); linkstamp="$rfbin.stamp"; linkwant="$rfstamp"; linkpid="$rfpid"; }
  mapfile -t inc_files < <(includes "$here/$port"/src/*.cu ${extra[@]+"${extra[@]}"})
  # (and the featuriser object the port links, by its stamp)
  objstamp=""; [ ${#link[@]} = 0 ] || objstamp="$linkwant"
  saved=""
  if [ -z "$incremental" ] && [ -x "$out" ]; then saved="$(cat "$out.arch" 2>/dev/null)" || saved=""; fi
  # Without nvcc we cannot ask its ptxas about threading. Allow the known split option
  # in this port's stamp only. The full comparison below still checks every other field.
  if [ -z "$nvcc_bin" ]; then
    ptxsplit=()
    if [[ "$saved" == "$arch $archflags ${ptx_threads[*]} "* ]]; then ptxsplit=("${ptx_threads[@]}"); fi
  fi
  # (the compiler's own target flags too: an H100's own build and --archs=90a share a name, sm_90a, and only the second
  # carries PTX for a newer card; and the toolkit whose runtime is linked in, or another --cuda-home would find the old program ready)
  stamp="$arch $archflags ${ptxsplit[*]+${ptxsplit[*]}} $objstamp splitdefault $rpath_dir ${cupti[*]+${cupti[*]}} ${cuda_link_libs[*]+${cuda_link_libs[*]}} $define_key $nvcc_env_key $(cat "$here/$port"/src/*.cu* ${extra[@]+"${extra[@]}"} "$here"/ef2/src/*.inc "$here"/af3/src/*.cuh "$here"/af3/src/*.h "$here"/cpp/*.h "$here"/cpp/af3/src/*.cuh "$here"/cpp/bioemu2/src/*.h "$here"/plm/*.cuh "$here"/cpp/featurise/*.h "$here"/cpp/featurise/*.inc "${feat_src[@]}" \
    ${inc_files[@]+"${inc_files[@]}"} | sha256sum | cut -c1-16)"
  # A header found via -I or CPATH can change outside the quoted-include walk above.
  # An incremental binary must not satisfy a subsequent ordinary build's ready check.
  [ -z "$incremental" ] || stamp="incremental $stamp"
  if [ "$saved" = "$stamp" ]; then ready+=("./cf-$port"); continue; fi
  if [ -z "$nvcc_bin" ]; then wait; missing_nvcc; fi
  building+=("./cf-$port")
  # (-O1: nvcc's -O is the HOST code's level - the device code is optimised either way, its SASS byte-identical
  # - and host -O3 was 40% of AF3's compile for no measurable run time; -O0 costs a fold 7%)
  # (compiled to an object while standalone.o builds, then linked once it has)
  # (a port's other src/*.cu - af2's fp8pair.cu - compiled as units of their own and linked: a kernel's code depends on the
  # size of the unit it is compiled in, af2/src/fp8pair.cuh)
  others=(); for x in "$here/$port"/src/*.cu; do [ "$(basename "$x")" = "$port.cu" ] || others+=("$x"); done
  # Start the heaviest AF3 Hopper TUs first so they overlap with smaller units instead of forming a serial tail.
  if [ "$port" = af3 ] && [ ${#others[@]} -gt 1 ]; then
    heavy=(); rest=()
    for x in "${others[@]}"; do
      case "$(basename "$x")" in
        tok90_tu.cu|gout90_tu.cu|tout90_tu.cu|flash90_keepkv_tu.cu|flash90_long.cu|flash90_4x4_8_tu.cu|flash90_4x4_8_l32_tu.cu|flash90_4x4_8_l48_tu.cu|flash90_4x4_8_l64_tu.cu|flash90_4x4_16_tu.cu|flash90_4x4_16_l32_tu.cu|flash90_4x4_16_l48_tu.cu|flash90_4x4_16_l64_tu.cu|opmfused90_tu.cu)
          heavy+=("$x") ;;
        *) rest+=("$x") ;;
      esac
    done
    others=(${heavy[@]+"${heavy[@]}"} ${rest[@]+"${rest[@]}"})
  fi
  # (msap and bioemu2 run ef2's trunk, whose e4m3 triangle kernels are a unit of ef2's own - fp8tri.cu - linked in too)
  case "$port" in msap|bioemu2) others+=("$here/ef2/src/fp8tri.cu") ;; esac
  # (af2 links omm's relax - AlphaFold2's amber relax, cf-af2 --relax - as a unit of its own: the CUDA backend in
  # omm/relax, the shared code in cpp/relax, both on its include path)
  # (and af3's Hopper units: the grid attention's, which its triangle attention launches, and the fused outer product's)
  [ "$port" != af2 ] || others+=("$here/omm/relax/relax_lib.cu" "$here"/af3/src/flash90*.cu "$here"/af3/src/opmfused90_tu.cu "$here/af3/src/tout90_tu.cu" "$here/af3/src/gout90_tu.cu")
  # (a port's units side by side, as many at once as the machine has cores: AF3's Hopper kernels are twenty of them, each
  # empty for another card)
  objs=(); for x in ${others[@]+"${others[@]}"}; do objs+=("$out.$(basename "$x" .cu).o"); done
  ( cd "$here/$port" && {
      subpids=(); cores=$(nproc 2>/dev/null || echo 2)
      compile_obj "$out.o" "src/$port.cu" $prio nvcc -O1 -std=c++17 $archflags ${ptxsplit[@]+"${ptxsplit[@]}"} \
        --default-stream per-thread $fast ${cupti[@]+"${cupti[@]}"} \
        ${defines[@]+"${defines[@]}"} >> "$log" 2>&1 & subpids+=($!)
      for x in ${others[@]+"${others[@]}"}; do
        while [ "$(jobs -rp | wc -l)" -ge "$cores" ]; do sleep 0.2; done
        inc=(); [ "$(basename "$x")" != relax_lib.cu ] || inc=(-I"$here/omm/relax" -I"$here/cpp/relax")
        # (their shared state a thread's own, as cf-af2 has it for --multi: af2.cu's LF_TLS)
        case "$port:$x" in af2:*/af3/src/*) inc=(-DLF_TLS=thread_local) ;; esac
        compile_obj "$out.$(basename "$x" .cu).o" "$x" $prio nvcc -O1 -std=c++17 $archflags \
          ${ptxsplit[@]+"${ptxsplit[@]}"} --default-stream per-thread $fast \
          ${cupti[@]+"${cupti[@]}"} ${defines[@]+"${defines[@]}"} ${inc[@]+"${inc[@]}"} >> "$log" 2>&1 & subpids+=($!)
      done
      subok=0; for sp in "${subpids[@]}"; do wait "$sp" || subok=1; done; [ $subok = 0 ]
    } \
    && until [ ${#link[@]} = 0 ] || [ "$(cat "$linkstamp" 2>/dev/null)" = "$linkwant" ]; do
         # A failed stamp write can also lose the failure marker. Check once more
         # after the producer exits in case it finished just after the first read.
         if [ -z "$linkpid" ] || ! kill -0 "$linkpid" 2>/dev/null; then
           [ "$(cat "$linkstamp" 2>/dev/null)" = "$linkwant" ] && break
           echo "FAILED $port: no featuriser object" >> "$log"; exit 1
         fi
         sleep 1; done \
    && if [ ${#cuda_link_libs[@]} -gt 0 ]; then
         g++ -Wl,--start-group "$out.o" ${objs[@]+"${objs[@]}"} ${link[@]+"${link[@]}"} \
           "${cuda_link_libs[@]}" -lcublas -lcublasLt -lcudart_static -lrt -lpthread -ldl -Wl,--end-group \
           ${rpath[@]+"${rpath[@]}"} -o "$out.building" >> "$log" 2>&1
       else
         nvcc ${archflags/--threads 0/} "$out.o" ${objs[@]+"${objs[@]}"} ${link[@]+"${link[@]}"} -lcublas -lcublasLt -ldl ${rpath[@]+"${rpath[@]}"} -o "$out.building" >> "$log" 2>&1
       fi \
    && { [ -n "$incremental" ] || rm -f "$out.o" "$out".*.o "$out.o.stamp" "$out".*.o.stamp; } \
    && rm -f "$out.arch" && mv "$out.building" "$out" && echo "$stamp" > "$out.arch" && echo "built $port for $arch" >> "$log" \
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
