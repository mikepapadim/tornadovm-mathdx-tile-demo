#!/usr/bin/env bash
# Kernel-only race: NVIDIA's C++ MathDx Tile samples vs the same kernels written in Java.
#   C++: the samples' own CUDA-event timing.   Java: nsys kernel time of the TornadoVM-generated kernels.
# Writes results/bench.json, which demo.sh and scripts/charts.py read. Run on an idle GPU.
set -euo pipefail
source "$(dirname "$0")/env.sh"
compile_demos
[ -x "$BUILD/nvidia/reg_least_squares" ] || bash "$DEMO_ROOT/scripts/build-nvidia-samples.sh"
export LD_LIBRARY_PATH="$CUDA135/lib:${LD_LIBRARY_PATH:-}"
WORK="$BUILD/bench"
mkdir -p "$WORK" "$DEMO_ROOT/results"
cd "$WORK"

if [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -ne 0 ]; then
    echo "the GPU is busy; run the benchmark on an idle GPU" >&2
    exit 1
fi

# NVIDIA C++: three runs each, keep the median.
cpp_rls() { "$BUILD/nvidia/reg_least_squares" | awk -v k="$1" '$0 ~ k {for (i = 1; i <= NF; i++) if ($i == "ms,") print $(i-1)}'; }
cpp_potrf() { "$BUILD/nvidia/blocked_potrf" | awk '/Blocked dx potrf/ {for (i = 1; i <= NF; i++) if ($i == "ms") print $(i-1)}'; }
median3() { sort -g | sed -n 2p; }
CPP_NORMAL=$(for _ in 1 2 3; do cpp_rls "Dx normal"; done | median3)
CPP_QR=$(for _ in 1 2 3; do cpp_rls "Dx Householder"; done | median3)
CPP_POTRF=$(for _ in 1 2 3; do cpp_potrf; done | median3)

# Java under nsys: profile the JVM itself, not the launcher (see TornadoVM's tile-api.rst).
tornado --printJavaFlags --jvm="$JVM_FLAGS" > flags.raw 2>/dev/null
python3 - flags.raw "$BUILD" > java.args <<'PY'
import sys
out = []
for token in open(sys.argv[1]).read().split():
    if token.endswith("/bin/java"):
        continue
    if token.startswith("@"):
        out.extend(open(token[1:]).read().split())
        continue
    out.append(token)
if "-m" in out:
    out = out[:out.index("-m")]
print("\n".join(out + ["-cp", sys.argv[2]]))
PY
profile_java() {   # $1 act class: run it under nsys and keep the per-kernel summary
    nsys profile -o "$1" --force-overwrite true -t cuda "$JAVA_HOME/bin/java" @java.args "demo.$1" > "$1.log" 2>&1
    nsys stats --force-export=true -r cuda_gpu_kern_sum "$1.nsys-rep" > "$1.kernels.txt" 2>/dev/null
}
kernel_ms() {   # $1 act class, $2 kernel name fragment: median kernel time in ms
    awk -v k="$2" '$0 ~ k {gsub(",", "", $5); printf "%.4f\n", $5 / 1e6}' "$1.kernels.txt"
}
profile_java Act1LeastSquares
profile_java Act2BlockedCholesky
JAVA_NORMAL=$(kernel_ms Act1LeastSquares normalEquations)
JAVA_QR=$(kernel_ms Act1LeastSquares householder)
JAVA_POTRF=$(kernel_ms Act2BlockedCholesky blockedPotrf)

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
cat > "$DEMO_ROOT/results/bench.json" <<JSON
{
  "gpu": "$GPU",
  "date": "$(date -u +%Y-%m-%d)",
  "races": [
    {"name": "reg_least_squares: normal equations", "detail": "10,000 x (100 x 8), cholesky_solve", "cpp_ms": $CPP_NORMAL, "java_ms": $JAVA_NORMAL},
    {"name": "reg_least_squares: Householder QR", "detail": "10,000 x (100 x 8), least_squares_solve", "cpp_ms": $CPP_QR, "java_ms": $JAVA_QR},
    {"name": "blocked_potrf", "detail": "400 x (512 x 512) FP64, 32 x 32 tiles", "cpp_ms": $CPP_POTRF, "java_ms": $JAVA_POTRF}
  ]
}
JSON
cat "$DEMO_ROOT/results/bench.json"
