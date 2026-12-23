// Copyright (c) 2025-2026 Naoki Masuyama
// SPDX-License-Identifier: MIT

import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.TreeSet;

/**
 * Evaluate stationary and class-incremental SOPPH cluster partitions.
 *
 * <pre>
 *     java MainSOPPH [--setting nonstationary|stationary|both] [--seed 0] [--trials 30]
 * </pre>
 */
public class MainSOPPH {
    // Load dataset ============
    static final String DATA_FILE = "../datasets/iris.csv";
    static final String DATASET_NAME = "Iris";
    // static final String DATA_FILE = "../datasets/optdigits.csv";
    // static final String DATASET_NAME = "OptDigits";

    static final String[] FIELDS = {
        "stored_nodes", "active_nodes", "clusters", "fit_seconds", "predict_seconds",
        "ari", "ami", "f1", "avg_incremental_ari", "avg_incremental_ami", "avg_incremental_f1"};

    // Every line of the file holds the features of one sample and its class label in the last
    // column.
    static boolean loadCsv(String path, List<double[]> data, List<Integer> target) {
        List<String> lines;
        try {
            lines = Files.readAllLines(Paths.get(path));
        } catch (IOException e) {
            return false;
        }
        for (String line : lines) {
            if (line.isEmpty()) {
                continue;
            }
            final String[] fields = line.split(",");
            final double[] row = new double[fields.length - 1];
            for (int f = 0; f < row.length; ++f) {
                row[f] = Double.parseDouble(fields[f].trim());
            }
            target.add((int) Double.parseDouble(fields[fields.length - 1].trim()));
            data.add(row);
        }
        return true;
    }

    // Random permutation of 0, ..., n - 1 (Fisher-Yates shuffle with rng)
    static int[] permutation(int n, Random rng) {
        final int[] order = new int[n];
        for (int i = 0; i < n; ++i) {
            order[i] = i;
        }
        for (int i = n - 1; i > 0; --i) {
            final int j = rng.nextInt(i + 1);
            final int tmp = order[i];
            order[i] = order[j];
            order[j] = tmp;
        }
        return order;
    }

    // Values of FIELDS for one trial (the last three only in the nonstationary setting)
    static double[] runTrial(int seed, List<double[]> data, List<Integer> target, String setting) {
        final Random rng = new Random(seed);
        final List<int[]> batches = new ArrayList<>();
        if (setting.equals("stationary")) {
            batches.add(permutation(data.size(), rng));
        } else {
            final int[] labels =
                new TreeSet<>(target).stream().mapToInt(Integer::intValue).toArray();
            for (int c : permutation(labels.length, rng)) {
                final List<Integer> indices = new ArrayList<>();
                for (int n = 0; n < target.size(); ++n) {
                    if (target.get(n) == labels[c]) {
                        indices.add(n);
                    }
                }
                final int[] order = permutation(indices.size(), rng);
                final int[] batch = new int[order.length];
                for (int i = 0; i < order.length; ++i) {
                    batch[i] = indices.get(order[i]);
                }
                batches.add(batch);
            }
        }

        final SOPPH model = new SOPPH();
        final List<double[]> inputs = new ArrayList<>();
        final List<Integer> truthList = new ArrayList<>();
        final double[] phaseAri = new double[batches.size()];
        final double[] phaseAmi = new double[batches.size()];
        final double[] phaseF1 = new double[batches.size()];
        double fitSeconds = 0.0;
        double predictSeconds = 0.0;
        for (int phase = 0; phase < batches.size(); ++phase) {
            final int[] indices = batches.get(phase);
            final double[][] batch = new double[indices.length][];
            for (int i = 0; i < indices.length; ++i) {
                batch[i] = data.get(indices[i]);
                inputs.add(batch[i]);
                truthList.add(target.get(indices[i]));
            }
            long start = System.nanoTime();
            model.fit(batch);
            fitSeconds += (System.nanoTime() - start) / 1.0e9;
            start = System.nanoTime();
            final int[] predicted = model.predict(inputs.toArray(new double[0][]));
            predictSeconds += (System.nanoTime() - start) / 1.0e9;
            final int[] truth = truthList.stream().mapToInt(Integer::intValue).toArray();
            if (setting.equals("nonstationary") && phase == 0) {
                phaseAri[phase] = Double.NaN;
                phaseAmi[phase] = Double.NaN;
            } else {
                phaseAri[phase] = SOPPHMetrics.adjustedRandScore(truth, predicted);
                phaseAmi[phase] = SOPPHMetrics.adjustedMutualInfoScore(truth, predicted);
            }
            phaseF1[phase] = SOPPHMetrics.mean(
                SOPPHMetrics.matchedClassF1(truth, predicted, SOPPHMetrics.uniqueSorted(truth)));
        }

        final int last = batches.size() - 1;
        final double[] result = {
            model.getNumNodes(), model.getNumActiveNodes(), model.getNumClusters(),
            fitSeconds, predictSeconds, phaseAri[last], phaseAmi[last], phaseF1[last]};
        if (!setting.equals("nonstationary")) {
            return result;
        }
        final double[] extended = Arrays.copyOf(result, result.length + 3);
        extended[result.length] = SOPPHMetrics.mean(Arrays.copyOfRange(phaseAri, 1, last + 1));
        extended[result.length + 1] = SOPPHMetrics.mean(Arrays.copyOfRange(phaseAmi, 1, last + 1));
        extended[result.length + 2] = SOPPHMetrics.mean(Arrays.copyOfRange(phaseF1, 1, last + 1));
        return extended;
    }

    public static void main(String[] args) throws IOException {
        final PrintStream out = new PrintStream(System.out, true, "UTF-8");
        String setting = "nonstationary";
        int seed = 0;
        int trials = 30;
        for (int a = 0; a + 1 < args.length; a += 2) {
            switch (args[a]) {
                case "--setting":
                    setting = args[a + 1];
                    break;
                case "--seed":
                    seed = Integer.parseInt(args[a + 1]);
                    break;
                case "--trials":
                    trials = Integer.parseInt(args[a + 1]);
                    break;
                default:
                    System.err.println("Unknown option: " + args[a]);
                    System.exit(1);
            }
        }
        if (!setting.equals("nonstationary") && !setting.equals("stationary")
            && !setting.equals("both")) {
            System.err.println("Unknown setting: " + setting);
            System.exit(1);
        }

        final List<double[]> data = new ArrayList<>();
        final List<Integer> target = new ArrayList<>();
        if (!loadCsv(DATA_FILE, data, target)) {
            System.err.println("Cannot open " + DATA_FILE);
            System.exit(1);
        }

        final String[] settings = setting.equals("both")
            ? new String[] {"nonstationary", "stationary"}
            : new String[] {setting};
        for (String current : settings) {
            out.print(String.format(Locale.ROOT,
                "\nSOPPH clustering: dataset=%s, setting=%s, seed=%d, trials=%d\n", DATASET_NAME,
                current, seed, trials));
            final List<double[]> results = new ArrayList<>();
            for (int t = seed; t < seed + trials; ++t) {
                results.add(runTrial(t, data, target, current));
            }
            for (int v = 0; v < results.get(0).length; ++v) {
                double mean = 0.0;
                for (double[] r : results) {
                    mean += r[v];
                }
                mean /= trials;
                String summary = String.format(Locale.ROOT, "%.4f", mean);
                if (trials > 1) {
                    double variance = 0.0;
                    for (double[] r : results) {
                        variance += (r[v] - mean) * (r[v] - mean);
                    }
                    summary += String.format(
                        Locale.ROOT, " \u00b1 %.4f", Math.sqrt(variance / (trials - 1)));
                }
                out.print(String.format(Locale.ROOT, "%28s: %s\n", FIELDS[v], summary));
            }
            out.print("\n");
        }
    }
}
