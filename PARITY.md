# Run NVIDIA’s Python kernels and TornadoVM on identical inputs

[NVIDIA’s regularized least-squares example](https://github.com/NVIDIA/CUDALibrarySamples/blob/5187533a04a9c0ab971ecbe5c59a8468a2fb7da1/MathDx/Tile/python/linalg/advanced/reg_least_squares.py) solves a batch of 10,000 systems two ways. The [Java port](src/demo/Act1LeastSquares.java) uses the same tile shapes and calls into the same MathDx operations. This check passes the actual Java inputs to the unmodified Python kernels so that the random number generators have no effect on the comparison.

## Run the Java side

Use Linux, an Ampere or newer NVIDIA GPU, [JBang](https://www.jbang.dev/download/), CUDA 13.5 with nvcc, tileiras and NVRTC, and the unpacked [MathDx Tile 0.5.0 package](https://developer.nvidia.com/mathdx-tile-downloads). Run from the demo repository root. Adjust the toolkit and library paths to match your installation.

```bash
export CUDA135=/usr/local/cuda-13.5
export MATHDX_HOME="$HOME/tools/mathdx-tile-0.5.0"
export CUDA_HOME="$CUDA135" CUDA_PATH="$CUDA135"
export PATH="$CUDA135/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA135/lib64:$CUDA135/lib:${LD_LIBRARY_PATH:-}"
jbang run Solve.java export
```

JBang selects JDK 25 and Maven Central artifacts for TornadoVM 8.3.1. The optional `export` argument writes four little-endian FP32 files under `build/parity` after the timed calls. Running again replaces these files. The two inputs have 128 rows per system. Rows 100–127 start at zero. Cholesky uses the zero padding directly. The QR kernel adds the eight regularization rows on the device. Each solution holds eight coefficients per system.

## Check with the upstream cuTile Python kernels

Use a clean Python 3.12 environment. The Python dependencies include the MathDx wheel providing `nvmath.tile.linalg`. The script imports two upstream files after checking their SHA-256 digests. Download just those files, or point the script at a trusted CUDALibrarySamples checkout at the pinned revision.

```bash
python3.12 -m venv build/py
build/py/bin/python -m pip install -r scripts/parity-requirements.txt
base=https://raw.githubusercontent.com/NVIDIA/CUDALibrarySamples/5187533a04a9c0ab971ecbe5c59a8468a2fb7da1
for file in common.py linalg/advanced/reg_least_squares.py; do
    path=build/samples/MathDx/Tile/python/$file
    mkdir -p "$(dirname "$path")"
    curl -fsSL "$base/MathDx/Tile/python/$file" -o "$path"
done
build/py/bin/python scripts/parity.py build/samples
```

## What matched

On an RTX 4090, Linux, driver 610.57.04, CUDA 13.5.79, JDK 25.0.2 and the versions above, the [observed run](results/parity.txt) produced the following maxima across **all 10,000 systems**. The built-in Java demo independently spot-checks every 97th system.

| Solver | Java vs FP64 | Python vs FP64 | Different Java/Python FP32 values by bit pattern |
|---|---:|---:|---:|
| Normal equations with Cholesky | 9.488e-7 | 9.488e-7 | 0 of 80,000 |
| Augmented Householder QR | 8.136e-7 | 8.136e-7 | 0 of 80,000 |

The reference uses NumPy FP64 to solve `(AᵀA + 0.1 I)x = Aᵀb`. For each comparison the error is the L2 norm of the difference divided by the reference norm, floored at 1e-12. A nonzero Cholesky status, non-finite error or maximum relative error of at least 1e-4 fails the check. Exact bit agreement is an observation on this configuration. Different architectures, compiler versions or input conditioning may change it. This comparison measures numerical agreement only.

The Java and Python tile APIs return multiple results. The solution comes from `.get(0)` for `choleskySolve` and `.get(2)` for `leastSquaresSolve`. Those correspond to Python’s `x, info` and `_, _, x`. A check against an independent reference helps catch selecting the wrong result or using the wrong layout.
