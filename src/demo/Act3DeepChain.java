package demo;

import static demo.Term.*;

import java.util.Random;

import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;
import uk.ac.manchester.tornado.api.WorkerGrid;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.enums.ProfilerMode;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.tile.DType;
import uk.ac.manchester.tornado.api.tile.FftLayout;
import uk.ac.manchester.tornado.api.tile.FillMode;
import uk.ac.manchester.tornado.api.tile.PartitionView;
import uk.ac.manchester.tornado.api.tile.Tile;
import uk.ac.manchester.tornado.api.tile.TileContext;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.cublas.CuBlas;
import uk.ac.manchester.tornado.cublas.enums.CuBlasOperation;
import uk.ac.manchester.tornado.cufft.CuFft;

/**
 * Act 3: a whole learning pipeline in one TaskGraph, eight tasks on four engines, no host round trip: spectral
 * features (cuFFT filter bank, KernelContext window, cuFFTDx convolution inside a tile kernel, cuBLAS projection,
 * KernelContext ReLU), then a ridge regression trained on them (cuBLAS Gram matrix, cuSolverDx Cholesky inside a tile
 * kernel) and evaluated (KernelContext).
 */
public class Act3DeepChain {

    static final int ROWS = 4096;
    static final int N = 64;
    static final int ROWS_PER_BLOCK = 4;
    static final int FEATURES = 32;
    static final float RIDGE = 1e-2f;

    public static void window(KernelContext context, FloatArray signals, FloatArray windowed) {
        int id = context.globalIdx;
        float w = 0.5f - 0.5f * TornadoMath.cos(2.0f * TornadoMath.floatPI() * (id % N) / N);
        windowed.set(id, signals.get(id) * w);
    }

    public static void convolve(TileContext tc, FloatArray windowed, FloatArray filterSpectra, FloatArray convolved) {
        int block = tc.bidX();
        PartitionView sv = tc.partition(tc.view(windowed, ROWS, N), ROWS_PER_BLOCK, N);
        PartitionView fv = tc.partition(tc.view(filterSpectra, ROWS, N, 2), ROWS_PER_BLOCK, N, 2);
        PartitionView cv = tc.partition(tc.view(convolved, ROWS, N), ROWS_PER_BLOCK, N);
        Tile product = tc.fft().complexMul(tc.fft().rfft(sv.load(block, 0), 1, FftLayout.FULL), fv.load(block, 0, 0));
        cv.store(tc.mul(tc.fft().irfft(product, 1, FftLayout.FULL), 1.0 / N), block, 0);
    }

    public static void relu(KernelContext context, FloatArray in, FloatArray out) {
        int id = context.globalIdx;
        out.set(id, TornadoMath.max(in.get(id), 0.0f));
    }

    /** (F^T F + ridge I) w = F^T y: one tile block, cuSolverDx Cholesky. */
    public static void ridgeSolve(TileContext tc, FloatArray gram, FloatArray rhs, FloatArray weights) {
        PartitionView gv = tc.partition(tc.view(gram, FEATURES, FEATURES), FEATURES, FEATURES);
        PartitionView rv = tc.partition(tc.view(rhs, FEATURES, 1), FEATURES, 1);
        PartitionView wv = tc.partition(tc.view(weights, FEATURES, 1), FEATURES, 1);
        Tile rows = tc.iota(DType.S32, FEATURES, 1);
        Tile columns = tc.iota(DType.S32, 1, FEATURES);
        Tile diagonal = tc.equalTo(tc.broadcast(rows, FEATURES, FEATURES), tc.broadcast(columns, FEATURES, FEATURES));
        Tile system = tc.add(gv.load(0, 0), tc.select(diagonal, tc.full(DType.F32, RIDGE, FEATURES, FEATURES), tc.zeros(DType.F32, FEATURES, FEATURES)));
        wv.store(tc.solver().choleskySolve(system, rv.load(0, 0), FillMode.LOWER).get(0), 0, 0);
    }

    public static void predict(KernelContext context, FloatArray features, FloatArray weights, FloatArray predictions) {
        int row = context.globalIdx;
        float s = 0.0f;
        for (int f = 0; f < FEATURES; f++) {
            s += features.get(row * FEATURES + f) * weights.get(f);
        }
        predictions.set(row, s);
    }

    static WorkerGrid threads(int global, int local) {
        WorkerGrid1D grid = new WorkerGrid1D(global);
        grid.setLocalWork(local, 1, 1);
        return grid;
    }

    public static void main(String[] args) {
        banner("ACT 3", "Feature extraction + model training: 8 tasks, 4 engines, 1 TaskGraph",
                "cuFFT -> KernelContext -> cuFFTDx (tile) -> cuBLAS -> KernelContext -> cuBLAS -> cuSolverDx (tile) -> KernelContext");
        pipeline(new String[][] { { "filter bank", "cuFFT" }, { "window", "KernelContext" }, { "convolve", "MathDx Tile" }, { "project", "cuBLAS" } });
        pipeline(new String[][] { { "ReLU", "KernelContext" }, { "Gram, F^T y", "cuBLAS" }, { "ridge solve", "MathDx Tile" }, { "predict", "KernelContext" } });

        var random = new Random(77);
        FloatArray signals = new FloatArray(ROWS * N);
        FloatArray filters = new FloatArray(ROWS * N * 2);
        FloatArray basis = new FloatArray(N * FEATURES);
        FloatArray targets = new FloatArray(ROWS);
        for (int i = 0; i < ROWS * N; i++) {
            signals.set(i, (float) random.nextGaussian());
        }
        for (int r = 0; r < ROWS; r++) {
            for (int k = 0; k < 8; k++) {
                filters.set(2 * (r * N + k), (float) (Math.exp(-k / 3.0) * (random.nextDouble() - 0.3)));
            }
        }
        for (int i = 0; i < N * FEATURES; i++) {
            basis.set(i, (float) (random.nextGaussian() / Math.sqrt(N)));
        }
        FloatArray filterSpectra = new FloatArray(ROWS * N * 2);
        FloatArray windowed = new FloatArray(ROWS * N);
        FloatArray convolved = new FloatArray(ROWS * N);
        FloatArray projected = new FloatArray(ROWS * FEATURES);
        FloatArray features = new FloatArray(ROWS * FEATURES);
        FloatArray gram = new FloatArray(FEATURES * FEATURES);
        FloatArray rhs = new FloatArray(FEATURES);
        FloatArray weights = new FloatArray(FEATURES);
        FloatArray predictions = new FloatArray(ROWS);

        // Targets from a hidden linear model of the (host-computed) features, plus noise: the pipeline must recover it.
        var hidden = new double[FEATURES];
        for (int f = 0; f < FEATURES; f++) {
            hidden[f] = random.nextGaussian();
        }
        var hostFeatures = hostFeatures(signals, filters, basis);
        for (int r = 0; r < ROWS; r++) {
            double y = 0;
            for (int f = 0; f < FEATURES; f++) {
                y += hostFeatures[r * FEATURES + f] * hidden[f];
            }
            targets.set(r, (float) (y + 0.01 * random.nextGaussian()));
        }

        int op = CuBlasOperation.CUBLAS_OP_N.operation();
        int opT = CuBlasOperation.CUBLAS_OP_T.operation();
        GridScheduler grid = new GridScheduler();
        grid.addWorkerGrid("chain.window", threads(ROWS * N, 256));
        grid.addWorkerGrid("chain.convolve", tileBlocks(ROWS / ROWS_PER_BLOCK));
        grid.addWorkerGrid("chain.relu", threads(ROWS * FEATURES, 256));
        grid.addWorkerGrid("chain.ridge", tileBlocks(1));
        grid.addWorkerGrid("chain.predict", threads(ROWS, 128));
        TaskGraph graph = new TaskGraph("chain") //
                .transferToDevice(DataTransferMode.FIRST_EXECUTION, signals, filters, basis, targets) //
                .libraryTask("filterBank", CuFft::cufftForwardC2C, filters, filterSpectra, N, ROWS) //
                .task("window", Act3DeepChain::window, new KernelContext(), signals, windowed) //
                .task("convolve", Act3DeepChain::convolve, new TileContext(), windowed, filterSpectra, convolved) //
                .libraryTask("project", CuBlas::cublasSgemm, op, op, FEATURES, ROWS, N, 1.0f, basis, FEATURES, convolved, N, 0.0f, projected, FEATURES) //
                .task("relu", Act3DeepChain::relu, new KernelContext(), projected, features) //
                .libraryTask("gram", CuBlas::cublasSgemm, op, opT, FEATURES, FEATURES, ROWS, 1.0f, features, FEATURES, features, FEATURES, 0.0f, gram, FEATURES) //
                .libraryTask("rhs", CuBlas::cublasSgemm, op, op, FEATURES, 1, ROWS, 1.0f, features, FEATURES, targets, ROWS, 0.0f, rhs, FEATURES) //
                .task("ridge", Act3DeepChain::ridgeSolve, new TileContext(), gram, rhs, weights) //
                .task("predict", Act3DeepChain::predict, new KernelContext(), features, weights, predictions) //
                .transferToHost(DataTransferMode.EVERY_EXECUTION, weights, predictions);
        var ms = new double[10];
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(grid).withProfiler(ProfilerMode.SILENT);
            plan.execute();
            for (int i = 0; i < ms.length; i++) {
                TornadoExecutionResult result = plan.execute();
                ms[i] = result.getProfilerResult().getTotalTime() / 1e6;
            }
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
        double ss = 0;
        double total = 0;
        double mean = 0;
        for (int r = 0; r < ROWS; r++) {
            mean += targets.get(r) / ROWS;
        }
        for (int r = 0; r < ROWS; r++) {
            ss += Math.pow(targets.get(r) - predictions.get(r), 2);
            total += Math.pow(targets.get(r) - mean, 2);
        }
        double r2 = 1 - ss / total;
        double weightError = 0;
        double weightNorm = 0;
        for (int f = 0; f < FEATURES; f++) {
            weightError += Math.pow(weights.get(f) - hidden[f], 2);
            weightNorm += hidden[f] * hidden[f];
        }
        double recovered = Math.sqrt(weightError / weightNorm);
        System.out.println();
        verdict(r2 > 0.99, fmt("model trained on %d x %d GPU-extracted features:  R^2 = %.5f", ROWS, FEATURES, r2));
        verdict(recovered < 0.05, fmt("hidden weights recovered to %.2e relative error", recovered));
        say(fmt("%swhole pipeline, 8 tasks:%s %s%.3f ms%s per run %s(median of %d, TornadoVM profiler)%s", BOLD, RESET, YELLOW + BOLD, median(ms), RESET, GREY, ms.length,
                RESET));
        System.out.println(fmt("RESULT act3 ms=%.3f r2=%.5f weight_err=%.2e", median(ms), r2, recovered));
    }

    static WorkerGrid tileBlocks(int blocks) {
        WorkerGrid1D grid = new WorkerGrid1D(blocks);
        grid.setLocalWork(1, 1, 1);
        return grid;
    }

    /** The features in double on the host: windowed circular convolution, projection, ReLU. */
    static double[] hostFeatures(FloatArray signals, FloatArray filters, FloatArray basis) {
        var out = new double[ROWS * FEATURES];
        var conv = new double[N];
        for (int r = 0; r < ROWS; r++) {
            for (int n = 0; n < N; n++) {
                double s = 0;
                for (int k = 0; k < 8; k++) {
                    int m = Math.floorMod(n - k, N);
                    double w = 0.5 - 0.5 * Math.cos(2 * Math.PI * m / N);
                    s += filters.get(2 * (r * N + k)) * signals.get(r * N + m) * w;
                }
                conv[n] = s;
            }
            for (int f = 0; f < FEATURES; f++) {
                double s = 0;
                for (int n = 0; n < N; n++) {
                    s += conv[n] * basis.get(n * FEATURES + f);
                }
                out[r * FEATURES + f] = Math.max(s, 0.0);
            }
        }
        return out;
    }
}
