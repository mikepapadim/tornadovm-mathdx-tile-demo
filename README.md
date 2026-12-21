<div align="center">

# Java × MathDx Tile

### NVIDIA's cuSolverDx, cuBLASDx and cuFFTDx, inlined into GPU kernels written in plain Java

[Compare Java with NVIDIA’s original Python kernels on the same 10,000 systems](PARITY.md) · [C++ kernel timings](#the-race)

<img src="docs/demo.svg" alt="The demo: Java tile kernels calling cuSolverDx, cuBLASDx and cuFFTDx, racing NVIDIA's C++ samples" width="100%">

</div>

---

## What is this?

CUDA 13.5 lets a **CUDA Tile** kernel call **SIMT library code**: `tileiras` picks a cuSolverDx / cuBLASDx /
cuFFTDx implementation for the tile's shape and precision and **inlines it into your kernel**. There is no
launch boundary and no round trip through global memory. NVIDIA ships this as
[MathDx Tile](https://developer.nvidia.com/mathdx-tile-downloads) for C++ and Python.

[TornadoVM](https://github.com/beehive-lab/TornadoVM) already compiles Java `TileContext` kernels to CUDA Tile.
[beehive-lab/TornadoVM#1446](https://github.com/beehive-lab/TornadoVM/pull/1446) adds the MathDx routines, so
this is all it takes from Java:

```java
public static void normalEquations(TileContext tc, FloatArray a, FloatArray b, FloatArray x) {
    int p = tc.bidX();
    PartitionView av = tc.partition(tc.view(a, BATCHES * 128, 8), 128, 8);
    // ... b, x views ...
    Tile at = tc.transpose(av.load(p, 0));
    Tile g  = tc.add(tc.matmul(at, av.load(p, 0)), lambdaI);                      // tile matmul
    xv.store(tc.solver().choleskySolve(g, tc.matmul(at, bv.load(p, 0)), FillMode.LOWER).get(0), p, 0);
}
```

which TornadoVM compiles to CUDA Tile C++ that calls NVIDIA's library directly:

```cpp
v27 = ct::matmul(v14, v26);
v30 = ct::matmul(v14, v29);
auto v31 = cusolverdx::tiles::cholesky_solve(v28, v30, cusolverdx::tiles::lower);
v32 = v31.F0;
```

## The race

The same kernels as NVIDIA's [MathDx Tile samples](https://github.com/NVIDIA/CUDALibrarySamples/tree/main/MathDx/Tile),
written in Java, against NVIDIA's C++ binaries built from the MathDx package. Kernel time only
(Java: nsys; C++: the samples' own CUDA events). Reproduce with `./bench.sh`.

<img src="docs/race.svg" alt="Kernel time, NVIDIA C++ samples vs Java" width="100%">

| Sample | NVIDIA C++ | Java (TornadoVM) |
|---|---|---|
| `reg_least_squares`, normal equations: 10,000 × (100×8), tile matmul + `cholesky_solve` | 96.9 µs | **93.9 µs** |
| `reg_least_squares`, Householder: `least_squares_solve` on the augmented system | 89.2 µs | **80.6 µs** |
| `blocked_potrf`: 400 FP64 512×512 Cholesky, 32×32 tiles, `cholesky_factor` + `triangular_solve` | 27.25 ms | **26.40 ms** |
| `fft_convolution_1d`: 1M rows, `rfft` · product · `irfft` ¹ | 0.218 ms | 0.218 ms |

¹ Measured with CUDA events, both kernels in one cubin and launched alternately (the sample has no timer); not part of `bench.sh`.

**One difference is alignment.** The generated views use `ct::assume_aligned(ptr, 16)`. The two solver samples pass raw pointers. The FFT sample also uses `assume_aligned`. On the normal-equations kernel,
removing the hint from the TornadoVM kernel brings it to exactly the sample's time (0.0972 ms both, A/B in one cubin).
Different timing methods and launch configurations limit what these numbers say about performance. They exclude JVM startup, JIT compilation and transfers.

## The show

`./demo.sh` (about 30 seconds once compiled; `NO_PAUSE=1` for no pauses):

| Act | What runs | Engines in one TaskGraph |
|---|---|---|
| **1** | 10,000 regularised least-squares problems, both of NVIDIA's kernels | MathDx Tile (cuSolverDx) |
| **2** | 400 FP64 512×512 blocked Cholesky factorisations | MathDx Tile (cuSolverDx + cuBLASDx) |
| **3** | A whole learning pipeline: spectral features → ridge regression, R² = 0.9999 | cuFFT → KernelContext → **cuFFTDx** → cuBLAS → KernelContext → cuBLAS → **cuSolverDx** → KernelContext |
| **4** | 16,384 nonlinear curve fits by Levenberg–Marquardt, converging live (quadratically) with the parameters resident on the GPU | KernelContext → cuBLAS (batched J<sup>T</sup>J) → **cuSolverDx** → KernelContext |
| **5** | 4,096 Gaussian processes regressed at once, plotted in the terminal | KernelContext → **cuSolverDx** → cuBLAS (strided batched) |

Every act checks its result (double-precision host references, convergence to the known truth) and prints ✔ / ✘.

## Run it

You need an Ampere or newer NVIDIA GPU, driver R580+, and:

1. **CUDA 13.5** (MathDx Tile 0.5.0 requires exactly 13.5). A user install is enough:
   `pip install --user "cuda-toolkit[nvcc,nvrtc,cublas,cusolver,cufft]==13.5.*" "nvidia-cuda-tileiras==13.5.*"`
2. **MathDx Tile 0.5.0**:
   `curl -LO https://developer.download.nvidia.com/compute/mathdx-tile/0.5.0/local_installers/mathdx-tile-linux-x86_64-0.5.0.tar.gz`
   and unpack it.
3. For the two least-squares kernels alone, [run with JBang](PARITY.md) and the released 8.3.1 jars. For the five acts use **TornadoVM 8.3.1** with JDK 21 and the CUDA backend. [PR #1446](https://github.com/beehive-lab/TornadoVM/pull/1446) has merged.
   ```bash
   git clone -b v8.3.1 https://github.com/beehive-lab/TornadoVM.git && cd TornadoVM && make BACKEND=cuda
   ```
4. Point `env.sh` at them (`TORNADOVM_SRC`, `MATHDX_HOME`, `CUDA135`), then:
   ```bash
   ./demo.sh                      # the show
   ./run.sh Act3DeepChain         # one act
   ./bench.sh                     # the kernel-only race; writes results/bench.json
   python3 scripts/charts.py      # docs/race.svg
   ```

## What else is in TornadoVM#1446

- **All of cuSolverDx's tile routines**: Cholesky, LU (± pivoting), QR, LQ, least squares, tridiagonal solve, symmetric /
  tridiagonal / generalized eigensolvers, SVD, bidiagonal SVD.
- **cuBLASDx**: `triangularSolve`, `tril`, `triu`. **cuFFTDx**: `fft`, `ifft`, `rfft`, `irfft`, `complexMul`.
- **Rank-4 tiles**, so 3-D complex volumes `(d0, d1, d2, 2)` work, and the CUDA Tile **worker-warp hint**
  (`tc.hintWorkerWarps(8)`), without which a 16384-point FFT does not compile.
- Ports of NVIDIA's samples as tests: the whole cuSolverDx simple set, `fft_convolution_1d/3d/3d_real/3d_split`,
  `mixed_precision_fft_1d`, `reg_least_squares`, `blocked_potrf`.

## Credits

NVIDIA MathDx Tile and the [CUDALibrarySamples](https://github.com/NVIDIA/CUDALibrarySamples/tree/main/MathDx/Tile)
whose kernels these demos port. [TornadoVM](https://github.com/beehive-lab/TornadoVM) by the Beehive Lab,
University of Manchester. Apache 2.0.
