package demo;

import static demo.Term.*;

import java.util.ArrayList;
import java.util.Random;

import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.tile.DType;
import uk.ac.manchester.tornado.api.tile.FillMode;
import uk.ac.manchester.tornado.api.tile.PartitionView;
import uk.ac.manchester.tornado.api.tile.Tile;
import uk.ac.manchester.tornado.api.tile.TileContext;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.cublas.CuBlas;
import uk.ac.manchester.tornado.cublas.enums.CuBlasOperation;

/**
 * Act 4: Levenberg-Marquardt on the GPU, live. Thousands of nonlinear curve fits f(t) = a exp(-b t) + c t + d, one
 * iteration per execute(): KernelContext evaluates residuals and Jacobians, cuBLAS forms J^T J and J^T r for every
 * problem (strided batched GEMM), a tile kernel solves each damped 4 x 4 system with cuSolverDx, KernelContext updates
 * the parameters, which never leave the GPU. The terminal shows the error falling.
 */
public class Act4LiveFitting {

    static final int PROBLEMS = 16384;
    static final int SAMPLES = 64;
    static final int P = 4;
    static final float DAMPING = 1e-6f;
    static final int ITERATIONS = 8;

    public static void residuals(KernelContext context, FloatArray t, FloatArray y, FloatArray params, FloatArray r, FloatArray jacobian) {
        int id = context.globalIdx;
        int b = id / SAMPLES;
        float a = params.get(b * P);
        float rate = params.get(b * P + 1);
        float slope = params.get(b * P + 2);
        float level = params.get(b * P + 3);
        float ti = t.get(id % SAMPLES);
        float decay = TornadoMath.exp(-rate * ti);
        r.set(id, y.get(id) - (a * decay + slope * ti + level));
        jacobian.set(id * P, decay);
        jacobian.set(id * P + 1, -a * ti * decay);
        jacobian.set(id * P + 2, ti);
        jacobian.set(id * P + 3, 1.0f);
    }

    public static void step(TileContext tc, FloatArray normal, FloatArray gradient, FloatArray delta) {
        int b = tc.bidX();
        PartitionView nv = tc.partition(tc.view(normal, PROBLEMS, P, P), 1, P, P);
        PartitionView gv = tc.partition(tc.view(gradient, PROBLEMS, P, 1), 1, P, 1);
        PartitionView dv = tc.partition(tc.view(delta, PROBLEMS, P, 1), 1, P, 1);
        Tile diagonal = tc.equalTo(tc.broadcast(tc.iota(DType.S32, P, 1), P, P), tc.broadcast(tc.iota(DType.S32, 1, P), P, P));
        Tile system = tc.add(tc.reshape(nv.load(b, 0, 0), P, P), tc.select(diagonal, tc.full(DType.F32, DAMPING, P, P), tc.zeros(DType.F32, P, P)));
        Tile solution = tc.solver().choleskySolve(system, tc.reshape(gv.load(b, 0, 0), P, 1), FillMode.LOWER).get(0);
        dv.store(tc.reshape(solution, 1, P, 1), b, 0, 0);
    }

    public static void update(KernelContext context, FloatArray params, FloatArray delta) {
        int id = context.globalIdx;
        params.set(id, params.get(id) + delta.get(id));
    }

    static double model(float[] p, double t) {
        return p[0] * Math.exp(-p[1] * t) + p[2] * t + p[3];
    }

    public static void main(String[] args) throws InterruptedException {
        banner("ACT 4", fmt("%,d nonlinear curve fits, live on the GPU", PROBLEMS),
                "Levenberg-Marquardt: KernelContext -> cuBLAS J^T J, J^T r -> cuSolverDx (tile) -> KernelContext, parameters stay on the device");
        var random = new Random(4502);
        FloatArray t = new FloatArray(SAMPLES);
        for (int i = 0; i < SAMPLES; i++) {
            t.set(i, 4.0f * i / (SAMPLES - 1));
        }
        var truth = new float[PROBLEMS * P];
        FloatArray y = new FloatArray(PROBLEMS * SAMPLES);
        FloatArray params = new FloatArray(PROBLEMS * P);
        for (int b = 0; b < PROBLEMS; b++) {
            float[] p = { 1 + random.nextFloat(), 0.5f + random.nextFloat(), random.nextFloat() - 0.5f, 2 * random.nextFloat() - 1 };
            for (int k = 0; k < P; k++) {
                truth[b * P + k] = p[k];
                params.set(b * P + k, p[k] * (0.7f + 0.6f * random.nextFloat()));
            }
            for (int i = 0; i < SAMPLES; i++) {
                // Exact data, so the error can fall to float rounding: with measurement noise it stops at the noise floor instead.
                y.set(b * SAMPLES + i, (float) model(p, t.get(i)));
            }
        }
        float[] start = new float[P];
        for (int k = 0; k < P; k++) {
            start[k] = params.get(k);
        }
        FloatArray r = new FloatArray(PROBLEMS * SAMPLES);
        FloatArray jacobian = new FloatArray(PROBLEMS * SAMPLES * P);
        FloatArray normal = new FloatArray(PROBLEMS * P * P);
        FloatArray gradient = new FloatArray(PROBLEMS * P);
        FloatArray delta = new FloatArray(PROBLEMS * P);

        int op = CuBlasOperation.CUBLAS_OP_N.operation();
        int opT = CuBlasOperation.CUBLAS_OP_T.operation();
        GridScheduler grid = new GridScheduler();
        WorkerGrid1D residualGrid = new WorkerGrid1D(PROBLEMS * SAMPLES);
        residualGrid.setLocalWork(256, 1, 1);
        WorkerGrid1D tiles = new WorkerGrid1D(PROBLEMS);
        tiles.setLocalWork(1, 1, 1);
        WorkerGrid1D updateGrid = new WorkerGrid1D(PROBLEMS * P);
        updateGrid.setLocalWork(64, 1, 1);
        grid.addWorkerGrid("lm.residuals", residualGrid);
        grid.addWorkerGrid("lm.step", tiles);
        grid.addWorkerGrid("lm.update", updateGrid);
        TaskGraph graph = new TaskGraph("lm") //
                .transferToDevice(DataTransferMode.FIRST_EXECUTION, t, y, params) //
                .task("residuals", Act4LiveFitting::residuals, new KernelContext(), t, y, params, r, jacobian) //
                .libraryTask("normal", CuBlas::cublasSgemmStridedBatched, op, opT, P, P, SAMPLES, 1.0f, jacobian, P, (long) SAMPLES * P, jacobian, P,
                        (long) SAMPLES * P, 0.0f, normal, P, (long) P * P, PROBLEMS) //
                .libraryTask("gradient", CuBlas::cublasSgemmStridedBatched, op, op, P, 1, SAMPLES, 1.0f, jacobian, P, (long) SAMPLES * P, r, SAMPLES,
                        (long) SAMPLES, 0.0f, gradient, P, (long) P, PROBLEMS) //
                .task("step", Act4LiveFitting::step, new TileContext(), normal, gradient, delta) //
                .task("update", Act4LiveFitting::update, new KernelContext(), params, delta) //
                .transferToHost(DataTransferMode.EVERY_EXECUTION, params);
        var history = new ArrayList<Double>();
        var iterationMs = new double[ITERATIONS - 1];
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graph.snapshot())) {
            plan.withGridScheduler(grid);
            for (int iteration = 1; iteration <= ITERATIONS; iteration++) {
                long t0 = System.nanoTime();
                plan.execute();
                if (iteration > 1) {
                    // Iteration 1 includes compiling the five tasks.
                    iterationMs[iteration - 2] = (System.nanoTime() - t0) / 1e6;
                }
                double worst = 0;
                for (int i = 0; i < PROBLEMS * P; i++) {
                    worst = Math.max(worst, Math.abs(params.get(i) - truth[i]));
                }
                history.add(worst);
                String colour = worst < 1e-4 ? GREEN : worst < 1e-2 ? YELLOW : RED;
                System.out.println(fmt("  iter %2d  %s%s%s  worst |theta - truth| over %,d fits: %s%9.2e%s", iteration, MAGENTA, sparkLog(history), RESET, PROBLEMS, colour,
                        worst, RESET));
                Thread.sleep(150);
            }
        } catch (InterruptedException e) {
            throw e;
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
        float[] fit = new float[P];
        for (int k = 0; k < P; k++) {
            fit[k] = params.get(k);
        }
        int width = 72;
        var xs = new double[3][];
        var ys = new double[3][];
        xs[0] = new double[SAMPLES];
        ys[0] = new double[SAMPLES];
        for (int i = 0; i < SAMPLES; i++) {
            xs[0][i] = t.get(i);
            ys[0][i] = y.get(i);
        }
        xs[1] = new double[width];
        ys[1] = new double[width];
        xs[2] = new double[width];
        ys[2] = new double[width];
        for (int i = 0; i < width; i++) {
            double ti = 4.0 * i / (width - 1);
            xs[1][i] = ti;
            ys[1][i] = model(start, ti);
            xs[2][i] = ti;
            ys[2][i] = model(fit, ti);
        }
        System.out.println();
        say(fmt("fit #0:  %s· data%s   %s─ initial guess%s   %s━ fitted%s", CYAN, RESET, RED, RESET, GREEN, RESET));
        plot(0, 4, new double[][] { xs[1], xs[2], xs[0] }, new double[][] { ys[1], ys[2], ys[0] }, new String[] { "─", "━", "·" }, new String[] { RED, GREEN, CYAN }, width, 14);
        double last = history.get(history.size() - 1);
        verdict(last < 1e-4, fmt("%,d fits converged quadratically in %d iterations, %.1f ms per iteration (median after the first, which compiles; 5 tasks, 3 engines, wall clock incl. copy-back)", PROBLEMS,
                ITERATIONS, median(iterationMs)));
        System.out.println(fmt("RESULT act4 ms_per_iter=%.3f final_err=%.2e", median(iterationMs), last));
    }
}
