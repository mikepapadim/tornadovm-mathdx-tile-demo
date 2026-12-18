# Settings for the demo scripts. Sourced by demo.sh, bench.sh and run.sh; override any of them in the environment.
# shellcheck shell=bash

DEMO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# A TornadoVM SDK built from the MathDx Tile branch (beehive-lab/TornadoVM#1446) with BACKEND=cuda, and its setvars.sh.
TORNADOVM_SRC="${TORNADOVM_SRC:-$HOME/TornadoVM-mathdx}"
# The unpacked MathDx Tile package (https://developer.nvidia.com/mathdx-tile-downloads): include/ and lib/.
MATHDX_HOME="${MATHDX_HOME:-$HOME/tools/mathdx-tile-0.5.0}"
# CUDA 13.5: nvcc + tileiras (MathDx Tile 0.5.0 requires exactly 13.5). The pip wheels in the user site work.
CUDA135="${CUDA135:-$HOME/.local/lib/python3.10/site-packages/nvidia/cu13}"

BUILD="$DEMO_ROOT/build"
JVM_FLAGS="-Xmx16g -Dtornado.enabled.backends=cuda -Dtornado.cuda.mathdx.home=$MATHDX_HOME -Dtornado.cuda.nvcc=$CUDA135/bin/nvcc -Dtornado.recover.bailout=False"

load_tornadovm() {
    # shellcheck disable=SC1091
    source "$TORNADOVM_SRC/setvars.sh"
    TORNADO_CP=$(ls "$TORNADOVM_HOME"/share/java/tornado/*.jar "$TORNADOVM_HOME"/share/java/tornado-misc/*.jar 2>/dev/null | tr '\n' ':')
}

compile_demos() {
    load_tornadovm
    mkdir -p "$BUILD"
    "$JAVA_HOME/bin/javac" -proc:none --release 21 --enable-preview -Xlint:-preview -cp "$TORNADO_CP" -d "$BUILD" "$DEMO_ROOT"/src/demo/*.java
}

run_act() {
    local act="$1"
    shift
    tornado --jvm="$JVM_FLAGS" --classpath "$BUILD" "demo.$act" "$@" 2>&1 | grep -v -E '^WARNING|^\s*$'
}
