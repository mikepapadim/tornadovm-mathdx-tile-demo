package demo;

import java.util.List;
import java.util.Locale;

/** Terminal graphics for the demos: colours, banners, bars, sparklines and small plots. ANSI only, no dependencies. */
public final class Term {

    public static final String RESET = "\033[0m";
    public static final String BOLD = "\033[1m";
    public static final String DIM = "\033[2m";
    public static final String GREEN = "\033[38;5;46m";
    public static final String NVIDIA = "\033[38;5;112m";
    public static final String JAVA = "\033[38;5;208m";
    public static final String CYAN = "\033[38;5;51m";
    public static final String MAGENTA = "\033[38;5;201m";
    public static final String YELLOW = "\033[38;5;226m";
    public static final String GREY = "\033[38;5;245m";
    public static final String RED = "\033[38;5;196m";

    private static final String SPARKS = " ▁▂▃▄▅▆▇█";

    private Term() {
    }

    public static void banner(String act, String title, String subtitle) {
        int width = Math.max(78, Math.max(act.length() + title.length() + 6, subtitle.length() + 4));
        String line = "━".repeat(width);
        System.out.println();
        System.out.println(MAGENTA + "┏" + line + "┓" + RESET);
        System.out.println(MAGENTA + "┃" + RESET + BOLD + pad("  " + act + "  " + title, width) + RESET + MAGENTA + "┃" + RESET);
        System.out.println(MAGENTA + "┃" + RESET + GREY + pad("  " + subtitle, width) + RESET + MAGENTA + "┃" + RESET);
        System.out.println(MAGENTA + "┗" + line + "┛" + RESET);
    }

    private static String pad(String s, int width) {
        return s.length() >= width ? s.substring(0, width) : s + " ".repeat(width - s.length());
    }

    public static void say(String text) {
        System.out.println("  " + text);
    }

    public static void ok(String text) {
        System.out.println("  " + GREEN + "✔ " + RESET + text);
    }

    public static void fail(String text) {
        System.out.println("  " + RED + "✘ " + RESET + text);
    }

    /** A green tick or a red cross, and the line. */
    public static void verdict(boolean good, String text) {
        if (good) {
            ok(text);
        } else {
            fail(text);
        }
    }

    public static String fmt(String format, Object... args) {
        return String.format(Locale.ROOT, format, args);
    }

    /** One horizontal bar, scaled to {@code max}, with its value printed after it. */
    public static void bar(String label, double value, double max, String unit, String colour) {
        int width = 46;
        int filled = (int) Math.round(width * Math.min(1.0, value / max));
        System.out.println(fmt("  %-30s %s%s%s%s %s%.3f %s%s", label, colour, "█".repeat(Math.max(filled, 1)), GREY, "░".repeat(width - Math.max(filled, 1)), BOLD,
                value, unit, RESET));
    }

    /** A sparkline of {@code values} on a log scale (for convergence). */
    public static String sparkLog(List<Double> values) {
        double lo = Double.MAX_VALUE;
        double hi = -Double.MAX_VALUE;
        for (double v : values) {
            double l = Math.log10(Math.max(v, 1e-12));
            lo = Math.min(lo, l);
            hi = Math.max(hi, l);
        }
        var out = new StringBuilder();
        for (double v : values) {
            double l = Math.log10(Math.max(v, 1e-12));
            int level = hi == lo ? 8 : (int) Math.round(1 + 7 * (l - lo) / (hi - lo));
            out.append(SPARKS.charAt(level));
        }
        return out.toString();
    }

    /** A character plot of up to three series over [x0, x1], each drawn with its own glyph and colour. */
    public static void plot(double x0, double x1, double[][] xs, double[][] ys, String[] glyphs, String[] colours, int width, int height) {
        double lo = Double.MAX_VALUE;
        double hi = -Double.MAX_VALUE;
        for (double[] series : ys) {
            for (double v : series) {
                lo = Math.min(lo, v);
                hi = Math.max(hi, v);
            }
        }
        double margin = 0.05 * (hi - lo + 1e-9);
        lo -= margin;
        hi += margin;
        String[][] grid = new String[height][width];
        for (String[] row : grid) {
            java.util.Arrays.fill(row, " ");
        }
        for (int s = 0; s < ys.length; s++) {
            for (int i = 0; i < ys[s].length; i++) {
                int c = (int) Math.round((width - 1) * (xs[s][i] - x0) / (x1 - x0));
                int r = (int) Math.round((height - 1) * (hi - ys[s][i]) / (hi - lo));
                if (c >= 0 && c < width && r >= 0 && r < height) {
                    grid[r][c] = colours[s] + glyphs[s] + RESET;
                }
            }
        }
        System.out.println("  " + GREY + "┌" + "─".repeat(width) + "┐" + RESET);
        for (String[] row : grid) {
            System.out.println("  " + GREY + "│" + RESET + String.join("", row) + GREY + "│" + RESET);
        }
        System.out.println("  " + GREY + "└" + "─".repeat(width) + "┘" + RESET);
    }

    /** A box with a TaskGraph drawn as stages of different engines. */
    public static void pipeline(String[][] stages) {
        var top = new StringBuilder("  ");
        var mid = new StringBuilder("  ");
        var bottom = new StringBuilder("  ");
        for (int i = 0; i < stages.length; i++) {
            String name = stages[i][0];
            String kind = stages[i][1];
            String colour = colourOf(kind);
            int w = Math.max(name.length(), kind.length()) + 2;
            top.append(colour).append("╭").append("─".repeat(w)).append("╮").append(RESET);
            mid.append(colour).append("│").append(BOLD).append(center(name, w)).append(RESET).append(colour).append("│").append(RESET);
            bottom.append(colour).append("│").append(center(kind, w)).append("│").append(RESET);
            if (i < stages.length - 1) {
                top.append("   ");
                mid.append(GREY).append(" ▶ ").append(RESET);
                bottom.append("   ");
            }
        }
        var base = new StringBuilder("  ");
        for (int i = 0; i < stages.length; i++) {
            String name = stages[i][0];
            String kind = stages[i][1];
            int w = Math.max(name.length(), kind.length()) + 2;
            base.append(colourOf(kind)).append("╰").append("─".repeat(w)).append("╯").append(RESET);
            if (i < stages.length - 1) {
                base.append("   ");
            }
        }
        System.out.println(top);
        System.out.println(mid);
        System.out.println(bottom);
        System.out.println(base);
    }

    private static String colourOf(String kind) {
        return switch (kind) {
            case "KernelContext" -> JAVA;
            case "MathDx Tile" -> NVIDIA;
            case "cuBLAS", "cuFFT" -> CYAN;
            default -> YELLOW;
        };
    }

    private static String center(String s, int w) {
        int left = (w - s.length()) / 2;
        return " ".repeat(left) + s + " ".repeat(w - s.length() - left);
    }

    /** Median of a sample, in place. */
    public static double median(double[] values) {
        var copy = values.clone();
        java.util.Arrays.sort(copy);
        return copy[copy.length / 2];
    }
}
