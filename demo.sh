#!/usr/bin/env bash
# Java x MathDx Tile: NVIDIA's cuSolverDx, cuBLASDx and cuFFTDx called from Java tile kernels, on one GPU.
#   ./demo.sh            the whole show, pausing between scenes
#   NO_PAUSE=1 ./demo.sh no pauses (recording);  FAST=1 skips the typing effect
set -euo pipefail
source "$(dirname "$0")/env.sh"

C_JAVA=$'\033[38;5;208m'; C_NV=$'\033[38;5;112m'; C_CYAN=$'\033[38;5;51m'; C_MAG=$'\033[38;5;201m'
C_GREY=$'\033[38;5;245m'; C_YEL=$'\033[38;5;226m'; B=$'\033[1m'; R=$'\033[0m'

type_out() {   # typewriter effect
    local text="$1"
    if [ -n "${FAST:-}" ]; then printf '%s\n' "$text"; return; fi
    local i
    for ((i = 0; i < ${#text}; i++)); do printf '%s' "${text:i:1}"; sleep 0.012; done
    printf '\n'
}
pause() { [ -n "${NO_PAUSE:-}" ] && sleep 1.2 || read -r -p $'\033[2m    [enter]\033[0m ' _; }
scene() { printf '\n%s%s▌ %s%s\n\n' "$C_MAG" "$B" "$*" "$R"; }

title() {
    clear || true
    local colours=(208 214 220 190 154 112)
    local i=0
    while IFS= read -r line; do
        printf '\033[1;38;5;%sm%s\033[0m\n' "${colours[i % 6]}" "$line"
        i=$((i + 1))
        [ -n "${FAST:-}" ] || sleep 0.06
    done < "$DEMO_ROOT/scripts/title.txt"
    echo
    type_out "  ${B}NVIDIA's device libraries, inlined into GPU kernels you write in plain Java.${R}"
    type_out "  ${C_GREY}cuSolverDx · cuBLASDx · cuFFTDx  through  CUDA 13.5 MathDx Tile  through  TornadoVM${R}"
}

java_to_cpp() {
    scene "One line of Java  →  one cuSolverDx call, compiled into the tile kernel"
    printf '%s' "$C_JAVA"
    sed -n '/public static void normalEquations/,/^    }/p' "$DEMO_ROOT/src/demo/Act1LeastSquares.java" | sed 's/^/    /'
    printf '%s\n' "$R"
    type_out "  ${C_GREY}TornadoVM compiles that method to CUDA Tile C++. The generated kernel calls NVIDIA's library directly:${R}"
    echo
    tornado --jvm="$JVM_FLAGS" --printKernel --classpath "$BUILD" demo.Act1LeastSquares 2>/dev/null \
        | sed -n '/void Act1LeastSquares_normalEquations/,/^}/p' \
        | grep -E 'tornado-mathdx|cusolverdx|ct::matmul|__tile_global__|\.F0|load\(' | sed 's|  // .*||' | cut -c1-150 \
        | sed -e "s/cusolverdx::tiles::[a-z_]*/${C_NV}${B}&${R}/g" -e "s/^/    /"
    echo
    type_out "  ${C_GREY}tileiras picks a cuSolverDx SIMT implementation for this tile shape and inlines it: no launch, no global round trip.${R}"
    pause
}

race() {
    scene "The race: NVIDIA's own C++ samples vs the same kernels written in Java"
    python3 - "$DEMO_ROOT/results/bench.json" <<'PY'
import json, sys, time, os
bench = json.load(open(sys.argv[1]))
fast = bool(os.environ.get("FAST"))
NV, JV, GR, B, R = "\033[38;5;112m", "\033[38;5;208m", "\033[38;5;245m", "\033[1m", "\033[0m"
width = 56
print(f"  {GR}{bench['gpu']} · kernel time (nsys / CUDA events) · lower is better{R}\n")
for race in bench["races"]:
    cpp, jv = race["cpp_ms"], race["java_ms"]
    unit, s = ("ms", 1) if cpp >= 1 else ("µs", 1000)
    top = max(cpp, jv)
    print(f"  {B}{race['name']}{R}  {GR}{race['detail']}{R}")
    for label, value, colour in (("NVIDIA C++", cpp, NV), ("Java      ", jv, JV)):
        n = max(1, round(width * value / top))
        print(f"    {label} ", end="", flush=True)
        for i in range(n):
            print(f"{colour}█{R}", end="", flush=True)
            if not fast:
                time.sleep(0.012)
        print(f"{GR}{'░' * (width - n)}{R} {B}{value * s:7.1f} {unit}{R}")
    print(f"    {JV}{B}Java {cpp / jv:.2f}x{R}\n")
PY
    type_out "  ${C_GREY}Why faster? Same library code. TornadoVM knows its buffers are aligned and says so (ct::assume_aligned(p, 16)).${R}"
    type_out "  ${C_GREY}The solver samples pass raw pointers. Measured on the normal-equations kernel: without the hint, Java runs at exactly the sample's speed.${R}"
    pause
}

finale() {
    scene "What just ran"
    cat <<TXT
  ${C_NV}■${R} NVIDIA MathDx Tile: cuSolverDx (all routines), cuBLASDx, cuFFTDx, inlined into ${B}Java${R} tile kernels
  ${C_JAVA}■${R} chained with KernelContext kernels and cuBLAS / cuFFT library tasks in ${B}one TaskGraph${R}, no host round trips
  ${C_CYAN}■${R} 10k least squares · 400 FP64 Cholesky · 8-task learning pipeline · 16k live nonlinear fits · 4k Gaussian processes

  ${C_GREY}TornadoVM PR  github.com/beehive-lab/TornadoVM/pull/1446     MathDx Tile  developer.nvidia.com/mathdx-tile-downloads${R}
TXT
    echo
}

compile_demos
title
pause
java_to_cpp
race
for act in Act1LeastSquares Act2BlockedCholesky Act3DeepChain Act4LiveFitting Act5GaussianProcesses; do
    run_act "$act" | grep -v '^RESULT'
    pause
done
finale
