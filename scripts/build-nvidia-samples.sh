#!/usr/bin/env bash
# Build NVIDIA's own MathDx Tile C++ samples (from the MathDx Tile package) for the race against Java.
# The only change is printing milliseconds with four decimals instead of two.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
E="$MATHDX_HOME/examples/cpp"
OUT="$BUILD/nvidia"
mkdir -p "$OUT"
NVCC="$CUDA135/bin/nvcc"
LIBS=(-L"$CUDA135/lib" -lcudart -l:libcublas.so.13 -l:libcublasLt.so.13 -l:libcusolver.so.12)
build() {
    local name="$1" source="$2"
    shift 2
    sed 's/%7.2f ms/%8.4f ms/g; s/%8.2f ms/%8.4f ms/g' "$E/$source" > "$OUT/$name.cu"
    "$NVCC" -O3 -std=c++20 -arch=native --enable-tile --tile-preview=simt "$@" -I "$E" -I "$MATHDX_HOME/include" -I "$CUDA135/include" \
        "$OUT/$name.cu" -o "$OUT/$name" "${LIBS[@]}"
    echo "built $OUT/$name"
}
build reg_least_squares cusolverdx/advanced/reg_least_squares.cu -Xtileiras=-l="$MATHDX_HOME/lib/cusolverdx.tilelib"
build blocked_potrf cusolverdx/advanced/blocked_potrf.cu -Xtileiras=-l="$MATHDX_HOME/lib/cusolverdx.tilelib" -Xtileiras=-l="$MATHDX_HOME/lib/cublasdx.tilelib"
