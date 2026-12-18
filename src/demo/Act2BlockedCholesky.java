package demo;

import static demo.Term.*;

import java.util.Random;

import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.TornadoExecutionResult;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.enums.ProfilerMode;
import uk.ac.manchester.tornado.api.tile.DType;
import uk.ac.manchester.tornado.api.tile.DiagMode;
import uk.ac.manchester.tornado.api.tile.FillMode;
import uk.ac.manchester.tornado.api.tile.PartitionView;
import uk.ac.manchester.tornado.api.tile.SideMode;
import uk.ac.manchester.tornado.api.tile.Tile;
import uk.ac.manchester.tornado.api.tile.TileContext;
import uk.ac.manchester.tornado.api.tile.TileResults;
import uk.ac.manchester.tornado.api.tile.TransposeMode;
import uk.ac.manchester.tornado.api.types.arrays.DoubleArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Act 2: 400 double-precision 512 x 512 Cholesky factorisations, far too large for one solver call, walked
 * left-looking over 32 x 32 tiles: tile matmuls update each panel, cuSolverDx factors the diagonal tile, cuBLASDx
 * solves the row panel. NVIDIA's blocked_potrf sample, in Java.
 */
public class Act2BlockedCholesky {

    static final int N = 512;
    static final int NB = 32;
    static final int TILES = N / NB;

    public static void blockedPotrf(TileContext tc, DoubleArray a, IntArray info, int batches) {
        PartitionView av = tc.partition(tc.view(a, batches * N, N), NB, NB);
        PartitionView iv = tc.partition(tc.view(info, batches), 1);
        int base = tc.bidX() * TILES;
        Tile status = tc.zeros(DType.S32, 1);
        for (int k = 0; k < TILES; k++) {
            Tile akk = av.load(base + k, k);
            for (int i = 0; i < k; i++) {
                Tile aik = av.load(base + i, k);
                akk = tc.sub(akk, tc.matmul(tc.transpose(aik), aik));
            }
            TileResults factored = tc.solver().choleskyFactor(akk, FillMode.UPPER);
            Tile ukk = factored.get(0);
            av.store(ukk, base + k, k);
            status = tc.add(status, tc.reshape(factored.get(1), 1));
            for (int j = k + 1; j < TILES; j++) {
                Tile akj = av.load(base + k, j);
                for (int i = 0; i < k; i++) {
                    akj = tc.sub(akj, tc.matmul(tc.transpose(av.load(base + i, k)), av.load(base + i, j)));
                }
                av.store(tc.blas().triangularSolve(ukk, akj, FillMode.UPPER, DiagMode.NON_UNIT, SideMode.LEFT, TransposeMode.TRANS), base + k, j);
            }
        }
        iv.store(status, tc.bidX());
    }

    public static void main(String[] args) {
        int batches = args.length > 0 ? Integer.parseInt(args[0]) : 400;
        banner("ACT 2", fmt("%d Cholesky factorisations of %d x %d doubles, in Java", batches, N, N),
                "NVIDIA blocked_potrf: tile matmul + cuSolverDx cholesky_factor + cuBLASDx triangular_solve per 32x32 tile");
        var random = new Random(512);
        DoubleArray original = new DoubleArray((long) batches * N * N);
        for (int p = 0; p < batches; p++) {
            long base = (long) p * N * N;
            for (int i = 0; i < N; i++) {
                original.set(base + (long) i * N + i, N + random.nextDouble());
                for (int j = i + 1; j < N; j++) {
                    double v = random.nextDouble() - 0.5;
                    original.set(base + (long) i * N + j, v);
                    original.set(base + (long) j * N + i, v);
                }
            }
        }
        DoubleArray a = new DoubleArray((long) batches * N * N);
        IntArray info = new IntArray(batches);
        WorkerGrid1D worker = new WorkerGrid1D(batches);
        worker.setLocalWork(1, 1, 1);
        TaskGraph graph = new TaskGraph("potrf").transferToDevice(DataTransferMode.EVERY_EXECUTION, a)
                .task("factor", Act2BlockedCholesky::blockedPotrf, new TileContext(), a, info, batches).transferToHost(DataTransferMode.UNDER_DEMAND, a, info);
        say(GREY + fmt("%.0f MB of matrices; each tile block owns one matrix and walks %d x %d tiles", batches * (double) N * N * 8 / 1e6, TILES, TILES) + RESET);
        var ms = new double[5];
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(new GridScheduler("potrf.factor", worker)).withProfiler(ProfilerMode.SILENT);
            TornadoExecutionResult result = null;
            for (int run = -1; run < ms.length; run++) {
                a.getSegment().copyFrom(original.getSegment());
                result = plan.execute();
                if (run >= 0) {
                    ms[run] = result.getProfilerResult().getDeviceKernelTime() / 1e6;
                }
            }
            result.transferToHost(a, info);
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
        int failed = 0;
        for (int p = 0; p < batches; p++) {
            failed += info.get(p) == 0 ? 0 : 1;
        }
        double worst = 0;
        long base = (long) (batches - 1) * N * N;
        for (int i = 0; i < N; i += 7) {
            for (int j = i; j < N; j += 5) {
                double s = 0;
                for (int k = 0; k <= i; k++) {
                    s += a.get(base + (long) k * N + i) * a.get(base + (long) k * N + j);
                }
                worst = Math.max(worst, Math.abs(s - original.get(base + (long) i * N + j)) / N);
            }
        }
        double t = median(ms);
        double gflops = batches * (N / 3.0 * N * N) / (t * 1e6);
        System.out.println();
        verdict(failed == 0 && worst < 1e-12, fmt("%d matrices factored in %.2f ms  (%.0f GFLOP/s FP64)   max |U^T U - A| / n = %.1e", batches, t, gflops, worst));
        System.out.println(fmt("RESULT act2 ms=%.3f gflops=%.1f err=%.2e", t, gflops, worst));
    }
}
