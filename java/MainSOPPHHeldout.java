// Copyright (c) 2025-2026 Naoki Masuyama
// SPDX-License-Identifier: MIT

import java.io.IOException;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.TreeSet;

/**
 * Run class-incremental SOPPH experiments on held-out samples.
 *
 * <pre>
 *     java MainSOPPHHeldout [--seed 0] [--trials 30]
 * </pre>
 *
 * <p>Every class is split once into 80% training and 20% test samples. Each trial changes the
 * class order and the training order within each class.
 */
public class MainSOPPHHeldout {
    // Load dataset ============
    static final String DATA_FILE = "../datasets/iris.csv";
    static final String DATASET_NAME = "Iris";
    // static final String DATA_FILE = "../datasets/optdigits.csv";
    // static final String DATASET_NAME = "OptDigits";

    static final String[] FIELDS = {
        "stored_nodes", "active_nodes", "clusters", "fit_seconds", "predict_seconds",
        "ari", "ami", "f1", "avg_incremental_ari", "avg_incremental_ami", "avg_incremental_f1",
        "bwt_ari", "bwt_ami", "bwt_f1"};

    // Values of FIELDS for one trial
    static double[] runTrial(int seed, List<double[]> data, List<Integer> target, int[] classes,
        List<int[]> trainIndices, List<int[]> testIndices) {
        final Random rng = new Random(seed);
        final int[] classPositions = MainSOPPH.permutation(classes.length, rng);
        final List<int[]> trainingOrder = new ArrayList<>();
        for (int[] indices : trainIndices) {
            final int[] order = MainSOPPH.permutation(indices.length, rng);
            final int[] shuffled = new int[order.length];
            for (int i = 0; i < order.length; ++i) {
                shuffled[i] = indices[order[i]];
            }
            trainingOrder.add(shuffled);
        }

        final SOPPH model = new SOPPH();
        final List<double[]> testData = new ArrayList<>();
        final List<Integer> testTarget = new ArrayList<>();
        final int[] classOrder = new int[classes.length];
        final int[][] phaseTruth = new int[classes.length][];
        final int[][] phasePredictions = new int[classes.length][];
        double fitSeconds = 0.0;
        double predictSeconds = 0.0;
        for (int phase = 0; phase < classes.length; ++phase) {
            final int position = classPositions[phase];
            final int[] indices = trainingOrder.get(position);
            final double[][] trainingData = new double[indices.length][];
            for (int i = 0; i < indices.length; ++i) {
                trainingData[i] = data.get(indices[i]);
            }
            long start = System.nanoTime();
            model.fit(trainingData);
            fitSeconds += (System.nanoTime() - start) / 1.0e9;
            for (int n : testIndices.get(position)) {
                testData.add(data.get(n));
                testTarget.add(target.get(n));
            }
            start = System.nanoTime();
            phasePredictions[phase] = model.predict(testData.toArray(new double[0][]));
            predictSeconds += (System.nanoTime() - start) / 1.0e9;
            phaseTruth[phase] = testTarget.stream().mapToInt(Integer::intValue).toArray();
            classOrder[phase] = classes[position];
        }

        final double[] m =
            SOPPHMetrics.computeContinualMetrics(classOrder, phaseTruth, phasePredictions);
        final double[] result = new double[FIELDS.length];
        result[0] = model.getNumNodes();
        result[1] = model.getNumActiveNodes();
        result[2] = model.getNumClusters();
        result[3] = fitSeconds;
        result[4] = predictSeconds;
        System.arraycopy(m, 0, result, 5, m.length);
        return result;
    }

    public static void main(String[] args) throws IOException {
        final PrintStream out = new PrintStream(System.out, true, "UTF-8");
        int seed = 0;
        int trials = 30;
        for (int a = 0; a + 1 < args.length; a += 2) {
            switch (args[a]) {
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

        final List<double[]> data = new ArrayList<>();
        final List<Integer> target = new ArrayList<>();
        if (!MainSOPPH.loadCsv(DATA_FILE, data, target)) {
            System.err.println("Cannot open " + DATA_FILE);
            System.exit(1);
        }

        // Split each class into 80% training and 20% test samples.
        final Random rng = new Random(seed);
        final int[] classes = new TreeSet<>(target).stream().mapToInt(Integer::intValue).toArray();
        final List<int[]> trainIndices = new ArrayList<>();
        final List<int[]> testIndices = new ArrayList<>();
        for (int label : classes) {
            final List<Integer> indices = new ArrayList<>();
            for (int n = 0; n < target.size(); ++n) {
                if (target.get(n) == label) {
                    indices.add(n);
                }
            }
            final int numTest = (int) Math.ceil(0.2 * indices.size());
            final int[] order = MainSOPPH.permutation(indices.size(), rng);
            final int[] test = new int[numTest];
            final int[] train = new int[order.length - numTest];
            for (int i = 0; i < order.length; ++i) {
                if (i < numTest) {
                    test[i] = indices.get(order[i]);
                } else {
                    train[i - numTest] = indices.get(order[i]);
                }
            }
            testIndices.add(test);
            trainIndices.add(train);
        }

        out.print(String.format(Locale.ROOT, "\nSOPPH held-out: dataset=%s, seed=%d, trials=%d\n",
            DATASET_NAME, seed, trials));
        final List<double[]> results = new ArrayList<>();
        for (int t = seed; t < seed + trials; ++t) {
            results.add(runTrial(t, data, target, classes, trainIndices, testIndices));
        }
        for (int v = 0; v < FIELDS.length; ++v) {
            double mean = 0.0;
            boolean defined = false;
            for (double[] r : results) {
                mean += r[v];
                defined |= !Double.isNaN(r[v]);
            }
            if (!defined && (FIELDS[v].equals("bwt_ari") || FIELDS[v].equals("bwt_ami"))) {
                out.print(String.format(Locale.ROOT, "%28s: undefined\n", FIELDS[v]));
                continue;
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
    }
}
