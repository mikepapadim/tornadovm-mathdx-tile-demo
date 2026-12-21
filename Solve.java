//JAVA 25
//DEPS io.github.beehive-lab:tornado-runtime:8.3.1-jdk22plus
//DEPS io.github.beehive-lab:tornado-drivers-cuda:8.3.1-jdk22plus
//SOURCES src/demo/Act1LeastSquares.java src/demo/Term.java
//JAVA_OPTIONS --enable-native-access=ALL-UNNAMED -Dtornado.recover.bailout=false
// SPDX-License-Identifier: Apache-2.0
import java.nio.file.Files;
import java.nio.file.Path;

/** Run just the two least-squares kernels with the released Maven artifacts. */
public class Solve {
    public static void main(String[] args) throws Exception {
        var home = System.getenv("MATHDX_HOME");
        var cuda = System.getenv("CUDA135");
        if (home == null || !Files.isRegularFile(Path.of(home, "lib", "cusolverdx.tilelib"))) {
            throw new IllegalArgumentException("Set MATHDX_HOME to the unpacked MathDx Tile 0.5.0 directory.");
        }
        if (cuda == null || !Files.isExecutable(Path.of(cuda, "bin", "nvcc"))) {
            throw new IllegalArgumentException("Set CUDA135 to the CUDA 13.5 toolkit root.");
        }
        System.setProperty("tornado.cuda.mathdx.home", home);
        System.setProperty("tornado.cuda.nvcc", Path.of(cuda, "bin", "nvcc").toString());
        demo.Act1LeastSquares.main(args);
    }
}
