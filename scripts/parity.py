#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run NVIDIA's two Python MathDx Tile sample kernels on the Java demo's exact inputs."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np


def array(name, shape):
    path = Path("build/parity") / (name + ".f32")
    if path.stat().st_size != int(np.prod(shape)) * 4:
        raise ValueError(f"Unexpected byte count in {path}")
    return np.fromfile(path, dtype="<f4").reshape(shape)


def relative_error(test, reference):
    delta = np.linalg.norm(test.astype(np.float64) - reference, axis=1)
    scale = np.maximum(np.linalg.norm(reference, axis=1), 1e-12)
    return float(np.max(delta / scale))


def compare(root):
    # Reuse the upstream kernels and cuda.core helpers verbatim from a pinned checkout.
    base = root.resolve() / "MathDx/Tile/python"
    for source, expected in (
        (base / "common.py", "9b5351edd7abd807c86fcc10d574b1b3189a891520a524597601f2d1b3d030f0"),
        (base / "linalg/advanced/reg_least_squares.py", "70dc41f1a6a7777c80438d8581ec3270231faf87de97c052d2fbdc6f1a341d3a"),
    ):
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected sample version: {source}. See the pinned commit in README.md.")
    sys.path.insert(0, str(base / "linalg/advanced"))
    import reg_least_squares as sample

    count, rows, cols = sample.BATCHES, sample.M_TILE, sample.N
    a = array("a", (count * rows, cols))
    b = array("b", (count * rows, 1))
    if np.any(a.reshape(count, rows, cols)[:, sample.M:]) or np.any(b.reshape(count, rows, 1)[:, sample.M:]):
        raise ValueError("Expected zero padding after the 100 data rows")
    runtime = sample.Runtime()
    da, db = runtime.to_device(a), runtime.to_device(b)
    status = runtime.full((count,), -1, np.int32)
    # Independent FP64 solution of the regularized system for every batch member.
    matrix = a.reshape(count, rows, cols).astype(np.float64)
    transpose = matrix.transpose(0, 2, 1)
    gram = transpose @ matrix + sample.LAMBDA * np.eye(cols)
    rhs = transpose @ b.reshape(count, rows, 1).astype(np.float64)
    reference = np.linalg.solve(gram, rhs).reshape(count, cols)
    print(f"{count} systems, {sample.M} x {cols}, padded to {rows} rows, lambda={sample.LAMBDA}")
    for name, kernel, extra in (("normal", sample.normal_equations_kernel, (status,)),
                                ("qr", sample.householder_kernel, ())):
        out = runtime.zeros((count * cols, 1), np.float32)
        runtime.launch(kernel, (da, db, out, *extra), grid=(count, 1, 1))
        runtime.sync()
        if extra and np.any(runtime.to_host(status) != 0):
            raise ValueError("Nonzero info from cholesky_solve")
        python = runtime.to_host(out).reshape(count, cols)
        java = array(name, python.shape)
        diffs = (relative_error(java, reference), relative_error(python, reference), relative_error(java, python))
        print(f"{name:6}  worst relative L2   Java/FP64 {diffs[0]:.3e}   Python/FP64 {diffs[1]:.3e}   Java/Python {diffs[2]:.3e}")
        bits = np.count_nonzero(java.view(np.uint32) != python.view(np.uint32))
        print(f"        FP32 bit patterns differing: {bits} of {java.size}")
        if not np.all(np.isfinite(diffs)) or max(diffs) >= 1e-4:
            raise ValueError("A solution exceeded the error tolerance")
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, help="path to NVIDIA/CUDALibrarySamples")
    compare(parser.parse_args().samples)
