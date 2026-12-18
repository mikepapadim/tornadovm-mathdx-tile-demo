package demo;

import static demo.Term.*;

import java.util.Random;

import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.enums.ProfilerMode;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.tile.FillMode;
import uk.ac.manchester.tornado.api.tile.PartitionView;
import uk.ac.manchester.tornado.api.tile.Tile;
import uk.ac.manchester.tornado.api.tile.TileContext;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.cublas.CuBlas;
import uk.ac.manchester.tornado.cublas.enums.CuBlasOperation;

/**
 * Act 5: 4,096 Gaussian-process regressions at once. KernelContext builds the RBF kernel matrices, a tile kernel
 * solves K alpha = y with cuSolverDx per problem, cuBLAS (strided batched GEMM) predicts at 128 query points each.
 */
public class Act5GaussianProcesses {

    static final int PROBLEMS = 4096;
    static final int TRAIN = 32;
    static final int QUERIES = 128;
    static final float LENGTH = 0.25f;
    static final float NOISE = 1e-2f;

    public static void trainKernel(KernelContext context, FloatArray x, FloatArray k) {
        int id = context.globalIdx;
        int b = id / (TRAIN * TRAIN);
        int i = (id / TRAIN) % TRAIN;
        int j = id % TRAIN;
        float d = x.get(b * TRAIN + i) - x.get(b * TRAIN + j);
        float value = TornadoMath.exp(-d * d / (2.0f * LENGTH * LENGTH));
        k.set(id, i == j ? value + NOISE : value);
    }

    public static void crossKernel(KernelContext context, FloatArray x, FloatArray queries, FloatArray ks) {
        int id = context.globalIdx;
        int b = id / (QUERIES * TRAIN);
        int q = (id / TRAIN) % QUERIES;
        int i = id % TRAIN;
        float d = queries.get(q) - x.get(b * TRAIN + i);
        ks.set(id, TornadoMath.exp(-d * d / (2.0f * LENGTH * LENGTH)));
    }

    public static void solve(TileContext tc, FloatArray k, FloatArray y, FloatArray alpha) {
        int b = tc.bidX();
        PartitionView kv = tc.partition(tc.view(k, PROBLEMS, TRAIN, TRAIN), 1, TRAIN, TRAIN);
        PartitionView yv = tc.partition(tc.view(y, PROBLEMS, TRAIN, 1), 1, TRAIN, 1);
        PartitionView av = tc.partition(tc.view(alpha, PROBLEMS, TRAIN, 1), 1, TRAIN, 1);
        Tile solution = tc.solver().choleskySolve(tc.reshape(kv.load(b, 0, 0), TRAIN, TRAIN), tc.reshape(yv.load(b, 0, 0), TRAIN, 1), FillMode.LOWER).get(0);
        av.store(tc.reshape(solution, 1, TRAIN, 1), b, 0, 0);
    }

    public static void main(String[] args) {
        banner("ACT 5", fmt("%,d Gaussian processes regressed at once", PROBLEMS), "KernelContext RBF kernels -> cuSolverDx Cholesky (tile) -> cuBLAS strided batched predictions");
        var random = new Random(4501);
        FloatArray x = new FloatArray(PROBLEMS * TRAIN);
        FloatArray y = new FloatArray(PROBLEMS * TRAIN);
        FloatArray queries = new FloatArray(QUERIES);
        var phase = new double[PROBLEMS];
        for (int b = 0; b < PROBLEMS; b++) {
            phase[b] = random.nextDouble() * Math.PI;
            for (int i = 0; i < TRAIN; i++) {
                double xi = random.nextDouble() * 2;
                x.set(b * TRAIN + i, (float) xi);
                y.set(b * TRAIN + i, (float) (Math.sin(3 * xi + phase[b]) + 0.05 * random.nextGaussian()));
            }
        }
        for (int q = 0; q < QUERIES; q++) {
            queries.set(q, 2.0f * q / (QUERIES - 1));
        }
        FloatArray k = new FloatArray(PROBLEMS * TRAIN * TRAIN);
        FloatArray ks = new FloatArray(PROBLEMS * QUERIES * TRAIN);
        FloatArray alpha = new FloatArray(PROBLEMS * TRAIN);
        FloatArray mean = new FloatArray(PROBLEMS * QUERIES);
        int op = CuBlasOperation.CUBLAS_OP_N.operation();
        GridScheduler grid = new GridScheduler();
        WorkerGrid1D kGrid = new WorkerGrid1D(PROBLEMS * TRAIN * TRAIN);
        kGrid.setLocalWork(256, 1, 1);
        WorkerGrid1D ksGrid = new WorkerGrid1D(PROBLEMS * QUERIES * TRAIN);
        ksGrid.setLocalWork(256, 1, 1);
        WorkerGrid1D blocks = new WorkerGrid1D(PROBLEMS);
        blocks.setLocalWork(1, 1, 1);
        grid.addWorkerGrid("gp.train", kGrid);
        grid.addWorkerGrid("gp.cross", ksGrid);
        grid.addWorkerGrid("gp.solve", blocks);
        TaskGraph graph = new TaskGraph("gp") //
                .transferToDevice(DataTransferMode.FIRST_EXECUTION, x, y, queries) //
                .task("train", Act5GaussianProcesses::trainKernel, new KernelContext(), x, k) //
                .task("cross", Act5GaussianProcesses::crossKernel, new KernelContext(), x, queries, ks) //
                .task("solve", Act5GaussianProcesses::solve, new TileContext(), k, y, alpha) //
                .libraryTask("predict", CuBlas::cublasSgemmStridedBatched, op, op, 1, QUERIES, TRAIN, 1.0f, alpha, 1, (long) TRAIN, ks, TRAIN, (long) QUERIES * TRAIN,
                        0.0f, mean, 1, (long) QUERIES, PROBLEMS) //
                .transferToHost(DataTransferMode.EVERY_EXECUTION, mean);
        var ms = new double[10];
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(grid).withProfiler(ProfilerMode.SILENT);
            plan.execute();
            for (int i = 0; i < ms.length; i++) {
                TornadoExecutionResult result = plan.execute();
                ms[i] = result.getProfilerResult().getDeviceKernelTime() / 1e6;
            }
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
        // Plot problem 0: training data, the truth and the GP mean.
        var tx = new double[TRAIN];
        var ty = new double[TRAIN];
        for (int i = 0; i < TRAIN; i++) {
            tx[i] = x.get(i);
            ty[i] = y.get(i);
        }
        var qx = new double[QUERIES];
        var truthY = new double[QUERIES];
        var meanY = new double[QUERIES];
        double rms = 0;
        for (int q = 0; q < QUERIES; q++) {
            qx[q] = queries.get(q);
            truthY[q] = Math.sin(3 * qx[q] + phase[0]);
            meanY[q] = mean.get(q);
        }
        for (int b = 0; b < PROBLEMS; b++) {
            for (int q = 8; q < QUERIES - 8; q++) {
                rms += Math.pow(mean.get(b * QUERIES + q) - Math.sin(3 * queries.get(q) + phase[b]), 2);
            }
        }
        rms = Math.sqrt(rms / (PROBLEMS * (QUERIES - 16)));
        say(fmt("GP #0:  %s● noisy training data%s   %s─ truth%s   %s━ GP mean (GPU)%s", YELLOW, RESET, GREY, RESET, NVIDIA, RESET));
        plot(0, 2, new double[][] { qx, qx, tx }, new double[][] { truthY, meanY, ty }, new String[] { "─", "━", "●" }, new String[] { GREY, NVIDIA, YELLOW }, 72, 14);
        verdict(rms < 0.1, fmt("%,d GPs x %d queries in %.2f ms of kernels; RMS error vs the true functions %.3f", PROBLEMS, QUERIES, median(ms), rms));
        System.out.println(fmt("RESULT act5 kernel_ms=%.3f rms=%.4f", median(ms), rms));
    }
}
