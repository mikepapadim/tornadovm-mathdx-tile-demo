package demo;

import static demo.Term.*;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.enums.ProfilerMode;
import uk.ac.manchester.tornado.api.tile.DType;
import uk.ac.manchester.tornado.api.tile.FillMode;
import uk.ac.manchester.tornado.api.tile.PartitionView;
import uk.ac.manchester.tornado.api.tile.Tile;
import uk.ac.manchester.tornado.api.tile.TileContext;
import uk.ac.manchester.tornado.api.tile.TransposeMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;

/**
 * Act 1: 10,000 regularised least-squares problems, each solved inside one CUDA Tile block by NVIDIA's cuSolverDx,
 * written in Java. The two kernels of NVIDIA's reg_least_squares sample: normal equations (tile matmuls + Cholesky in
 * registers) and Householder QR of the augmented system.
 */
public class Act1LeastSquares {

    static final int M = 100;
    static final int M_TILE = 128;
    static final int N = 8;
    static final int BATCHES = 10000;
    static final float LAMBDA = 0.1f;

    /** (A^T A + lambda I) x = A^T b, built with tile matmuls and solved by cuSolverDx, one block per problem. */
    public static void normalEquations(TileContext tc, FloatArray a, FloatArray b, FloatArray x) {
        int p = tc.bidX();
        PartitionView av = tc.partition(tc.view(a, BATCHES * M_TILE, N), M_TILE, N);
        PartitionView bv = tc.partition(tc.view(b, BATCHES * M_TILE, 1), M_TILE, 1);
        PartitionView xv = tc.partition(tc.view(x, BATCHES * N, 1), N, 1);
        Tile at = tc.transpose(av.load(p, 0));
        Tile index = tc.iota(DType.S32, N, N);
        Tile eight = tc.full(DType.S32, N, N, N);
        Tile lambdaI = tc.select(tc.equalTo(tc.div(index, eight), tc.remainder(index, eight)), tc.full(DType.F32, LAMBDA, N, N), tc.zeros(DType.F32, N, N));
        Tile g = tc.add(tc.matmul(at, av.load(p, 0)), lambdaI);
        xv.store(tc.solver().choleskySolve(g, tc.matmul(at, bv.load(p, 0)), FillMode.LOWER).get(0), p, 0);
    }

    /** The same problem as least squares on [A; sqrt(lambda) I], solved by Householder QR (cuSolverDx). */
    public static void householder(TileContext tc, FloatArray a, FloatArray b, FloatArray x, float scale) {
        int p = tc.bidX();
        PartitionView av = tc.partition(tc.view(a, BATCHES * M_TILE, N), M_TILE, N);
        PartitionView bv = tc.partition(tc.view(b, BATCHES * M_TILE, 1), M_TILE, 1);
        PartitionView xv = tc.partition(tc.view(x, BATCHES * N, 1), N, 1);
        Tile index = tc.iota(DType.S32, M_TILE, N);
        Tile eight = tc.full(DType.S32, N, M_TILE, N);
        Tile row = tc.sub(tc.div(index, eight), tc.full(DType.S32, M, M_TILE, N));
        Tile regulariser = tc.select(tc.equalTo(row, tc.remainder(index, eight)), tc.full(DType.F32, scale, M_TILE, N), tc.zeros(DType.F32, M_TILE, N));
        Tile augmented = tc.add(av.load(p, 0), regulariser);
        xv.store(tc.solver().leastSquaresSolve(augmented, bv.load(p, 0), TransposeMode.NO_TRANS).get(2), p, 0);
    }

    static double run(TaskGraph graph, String task, FloatArray x, int runs) {
        WorkerGrid1D worker = new WorkerGrid1D(BATCHES);
        worker.setLocalWork(1, 1, 1);
        var ms = new double[runs];
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(new GridScheduler(task, worker)).withProfiler(ProfilerMode.SILENT);
            TornadoExecutionResult result = plan.execute();
            for (int i = 0; i < runs; i++) {
                result = plan.execute();
                ms[i] = result.getProfilerResult().getDeviceKernelTime() / 1e6;
            }
            result.transferToHost(x);
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
        return median(ms);
    }

    /** Worst relative error against the normal equations solved in double on the host. */
    static double check(FloatArray a, FloatArray b, FloatArray x) {
        double worst = 0;
        for (int p = 0; p < BATCHES; p += 97) {
            var g = new double[N][N + 1];
            for (int r = 0; r < M; r++) {
                for (int i = 0; i < N; i++) {
                    double ari = a.get((p * M_TILE + r) * N + i);
                    g[i][N] += ari * b.get(p * M_TILE + r);
                    for (int j = 0; j < N; j++) {
                        g[i][j] += ari * a.get((p * M_TILE + r) * N + j);
                    }
                }
            }
            for (int i = 0; i < N; i++) {
                g[i][i] += LAMBDA;
            }
            for (int k = 0; k < N; k++) {
                for (int i = k + 1; i < N; i++) {
                    double f = g[i][k] / g[k][k];
                    for (int j = k; j <= N; j++) {
                        g[i][j] -= f * g[k][j];
                    }
                }
            }
            var sol = new double[N];
            double err = 0;
            double norm = 0;
            for (int i = N - 1; i >= 0; i--) {
                double s = g[i][N];
                for (int j = i + 1; j < N; j++) {
                    s -= g[i][j] * sol[j];
                }
                sol[i] = s / g[i][i];
                err += Math.pow(x.get(p * N + i) - sol[i], 2);
                norm += sol[i] * sol[i];
            }
            worst = Math.max(worst, Math.sqrt(err / norm));
        }
        return worst;
    }

    // This optional export runs after the timed calls. Python reads the same FP32 inputs, padding and outputs.
    private static void export(FloatArray a, FloatArray b, FloatArray x, FloatArray qr) throws IOException {
        Path directory = Files.createDirectories(Path.of("build", "parity"));
        FloatArray[] arrays = {a, b, x, qr};
        String[] names = {"a", "b", "normal", "qr"};
        for (int i = 0; i < arrays.length; i++) {
            ByteBuffer bytes = ByteBuffer.allocate(arrays[i].getSize() * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
            bytes.asFloatBuffer().put(arrays[i].toHeapArray());
            Files.write(directory.resolve(names[i] + ".f32"), bytes.array());
        }
        System.out.println("Exported FP32 inputs and solutions to " + directory);
    }

    public static void main(String[] args) throws IOException {
        banner("ACT 1", "10,000 least-squares solves, one cuSolverDx call each, written in Java",
                "NVIDIA reg_least_squares: 100x8 problems, tile matmuls + Cholesky / Householder QR in registers");
        var random = new Random(2026);
        FloatArray a = new FloatArray(BATCHES * M_TILE * N);
        FloatArray b = new FloatArray(BATCHES * M_TILE);
        for (int p = 0; p < BATCHES; p++) {
            for (int r = 0; r < M; r++) {
                for (int c = 0; c < N; c++) {
                    a.set((p * M_TILE + r) * N + c, random.nextFloat() * 2 - 1);
                }
                b.set(p * M_TILE + r, random.nextFloat() * 2 - 1);
            }
        }
        FloatArray x = new FloatArray(BATCHES * N);
        FloatArray xQr = new FloatArray(BATCHES * N);
        say(GREY + "compiling Java -> CUDA Tile C++ -> tileiras (inlines cuSolverDx SIMT code into the tile kernel) ..." + RESET);
        double normal = run(new TaskGraph("rls").transferToDevice(DataTransferMode.FIRST_EXECUTION, a, b)
                .task("normal", Act1LeastSquares::normalEquations, new TileContext(), a, b, x).transferToHost(DataTransferMode.UNDER_DEMAND, x), "rls.normal", x, 20);
        double qr = run(new TaskGraph("rlsQr").transferToDevice(DataTransferMode.FIRST_EXECUTION, a, b)
                .task("householder", Act1LeastSquares::householder, new TileContext(), a, b, xQr, (float) Math.sqrt(LAMBDA))
                .transferToHost(DataTransferMode.UNDER_DEMAND, xQr), "rlsQr.householder", xQr, 20);
        if (args.length == 1 && args[0].equals("export")) {
            export(a, b, x, xQr);
        }
        double errNormal = check(a, b, x);
        double errQr = check(a, b, xQr);
        System.out.println();
        verdict(errNormal < 1e-4, fmt("normal equations (choleskySolve)   %8.4f ms   rel. error %.1e", normal, errNormal));
        verdict(errQr < 1e-4, fmt("Householder QR (leastSquaresSolve) %8.4f ms   rel. error %.1e", qr, errQr));
        say(GREY + "(TornadoVM profiler time, includes launch overhead; kernel-only nsys numbers in the race below)" + RESET);
        System.out.println(fmt("RESULT act1 normal_ms=%.4f qr_ms=%.4f normal_err=%.2e qr_err=%.2e", normal, qr, errNormal, errQr));
    }
}
