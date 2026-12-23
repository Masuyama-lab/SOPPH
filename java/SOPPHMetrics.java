// Copyright (c) 2025-2026 Naoki Masuyama
// SPDX-License-Identifier: MIT

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Evaluation metrics: ARI, AMI, class-matched F1, and class-incremental metrics.
 *
 * <p>ARI and AMI follow scikit-learn (AMI: arithmetic mean of the two entropies as the normalizer,
 * natural logarithm). Classes are matched to clusters by maximum overlap (Hungarian method).
 */
public final class SOPPHMetrics {
    private SOPPHMetrics() {}

    static int[] uniqueSorted(int[] values) {
        return Arrays.stream(values).distinct().sorted().toArray();
    }

    /** Contingency table: rows follow the sorted labels of truth, columns those of prediction. */
    static double[][] contingencyTable(int[] truth, int[] prediction) {
        final int[] classes = uniqueSorted(truth);
        final int[] clusters = uniqueSorted(prediction);
        final double[][] table = new double[classes.length][clusters.length];
        for (int n = 0; n < truth.length; ++n) {
            table[Arrays.binarySearch(classes, truth[n])]
                [Arrays.binarySearch(clusters, prediction[n])] += 1.0;
        }
        return table;
    }

    public static double adjustedRandScore(int[] truth, int[] prediction) {
        final double[][] table = contingencyTable(truth, prediction);
        final double n = truth.length;
        final double[] rows = new double[table.length];
        final double[] cols = new double[table[0].length];
        double sumSquares = 0.0;
        for (int i = 0; i < table.length; ++i) {
            for (int j = 0; j < table[i].length; ++j) {
                rows[i] += table[i][j];
                cols[j] += table[i][j];
                sumSquares += table[i][j] * table[i][j];
            }
        }
        double rowSquares = 0.0;
        double colSquares = 0.0;
        for (double r : rows) {
            rowSquares += r * r;
        }
        for (double c : cols) {
            colSquares += c * c;
        }
        // pair confusion matrix
        final double tp = sumSquares - n;
        final double fp = colSquares - sumSquares;
        final double fn = rowSquares - sumSquares;
        final double tn = n * n - fp - fn - sumSquares;
        if (fn == 0.0 && fp == 0.0) {
            return 1.0;
        }
        return 2.0 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn));
    }

    public static double adjustedMutualInfoScore(int[] truth, int[] prediction) {
        final double[][] table = contingencyTable(truth, prediction);
        final int numClasses = table.length;
        final int numClusters = table[0].length;
        if (numClasses == 1 && numClusters == 1) {
            return 1.0;
        }
        final int count = truth.length;
        final double n = count;
        final double[] a = new double[numClasses];
        final double[] b = new double[numClusters];
        for (int i = 0; i < numClasses; ++i) {
            for (int j = 0; j < numClusters; ++j) {
                a[i] += table[i][j];
                b[j] += table[i][j];
            }
        }
        double mi = 0.0;
        for (int i = 0; i < numClasses; ++i) {
            for (int j = 0; j < numClusters; ++j) {
                if (table[i][j] > 0.0) {
                    mi += table[i][j] / n * Math.log(n * table[i][j] / (a[i] * b[j]));
                }
            }
        }
        double hTrue = 0.0;
        double hPred = 0.0;
        for (double x : a) {
            hTrue -= x / n * Math.log(x / n);
        }
        for (double x : b) {
            hPred -= x / n * Math.log(x / n);
        }
        // expected mutual information under the hypergeometric model
        final double[] logFactorial = new double[count + 1];
        for (int k = 1; k <= count; ++k) {
            logFactorial[k] = logFactorial[k - 1] + Math.log(k);
        }
        double emi = 0.0;
        for (double ai : a) {
            for (double bj : b) {
                final int ia = (int) ai;
                final int ib = (int) bj;
                for (int nij = Math.max(1, ia + ib - count); nij <= Math.min(ia, ib); ++nij) {
                    final double logP = logFactorial[ia] + logFactorial[ib]
                        + logFactorial[count - ia] + logFactorial[count - ib]
                        - logFactorial[count] - logFactorial[nij] - logFactorial[ia - nij]
                        - logFactorial[ib - nij] - logFactorial[count - ia - ib + nij];
                    emi += nij / n * Math.log(n * nij / (ai * bj)) * Math.exp(logP);
                }
            }
        }
        double denominator = 0.5 * (hTrue + hPred) - emi;
        final double eps = Math.ulp(1.0);
        denominator = denominator < 0.0 ? Math.min(denominator, -eps) : Math.max(denominator, eps);
        return (mi - emi) / denominator;
    }

    /**
     * Assignment of rows to columns that maximizes the total score (Hungarian method). Returns the
     * column of every row, -1 for rows left unassigned.
     */
    static int[] maxAssignment(double[][] score) {
        final int rows = score.length;
        final int cols = score[0].length;
        final boolean transposed = rows > cols;
        final int n = transposed ? cols : rows;
        final int m = transposed ? rows : cols;
        final double[] u = new double[n + 1];
        final double[] v = new double[m + 1];
        final int[] p = new int[m + 1];
        final int[] way = new int[m + 1];
        for (int i = 1; i <= n; ++i) {
            p[0] = i;
            int j0 = 0;
            final double[] minv = new double[m + 1];
            Arrays.fill(minv, Double.POSITIVE_INFINITY);
            final boolean[] used = new boolean[m + 1];
            do {
                used[j0] = true;
                final int i0 = p[j0];
                double delta = Double.POSITIVE_INFINITY;
                int j1 = 0;
                for (int j = 1; j <= m; ++j) {
                    if (!used[j]) {
                        final double cost =
                            transposed ? -score[j - 1][i0 - 1] : -score[i0 - 1][j - 1];
                        final double current = cost - u[i0] - v[j];
                        if (current < minv[j]) {
                            minv[j] = current;
                            way[j] = j0;
                        }
                        if (minv[j] < delta) {
                            delta = minv[j];
                            j1 = j;
                        }
                    }
                }
                for (int j = 0; j <= m; ++j) {
                    if (used[j]) {
                        u[p[j]] += delta;
                        v[j] -= delta;
                    } else {
                        minv[j] -= delta;
                    }
                }
                j0 = j1;
            } while (p[j0] != 0);
            do {
                final int j1 = way[j0];
                p[j0] = p[j1];
                j0 = j1;
            } while (j0 != 0);
        }
        final int[] column = new int[rows];
        Arrays.fill(column, -1);
        for (int j = 1; j <= m; ++j) {
            if (p[j] != 0) {
                if (transposed) {
                    column[j - 1] = p[j] - 1;
                } else {
                    column[p[j] - 1] = j - 1;
                }
            }
        }
        return column;
    }

    /**
     * Match classes to clusters by maximum overlap and return class-wise F1. Rows follow the given
     * class order. Classes without a matched cluster receive F1 zero.
     */
    public static double[] matchedClassF1(int[] truth, int[] prediction, int[] classes) {
        final int[] clusters = uniqueSorted(prediction);
        final double[][] overlap = new double[classes.length][clusters.length];
        for (int n = 0; n < truth.length; ++n) {
            for (int c = 0; c < classes.length; ++c) {
                if (truth[n] == classes[c]) {
                    overlap[c][Arrays.binarySearch(clusters, prediction[n])] += 1.0;
                }
            }
        }
        final double[] rowSum = new double[classes.length];
        final double[] colSum = new double[clusters.length];
        for (int c = 0; c < classes.length; ++c) {
            for (int k = 0; k < clusters.length; ++k) {
                rowSum[c] += overlap[c][k];
                colSum[k] += overlap[c][k];
            }
        }
        final int[] column = maxAssignment(overlap);
        final double[] f1 = new double[classes.length];
        for (int c = 0; c < classes.length; ++c) {
            if (column[c] >= 0) {
                f1[c] = 2.0 * overlap[c][column[c]] / (rowSum[c] + colSum[column[c]]);
            }
        }
        return f1;
    }

    public static double mean(double[] values) {
        double total = 0.0;
        for (double v : values) {
            total += v;
        }
        return values.length == 0 ? Double.NaN : total / values.length;
    }

    private static double mean(List<Double> values) {
        return mean(values.stream().mapToDouble(Double::doubleValue).toArray());
    }

    /**
     * Final, average incremental, and backward-transfer metrics. phaseTruth[j] and
     * phasePredictions[j] hold the test labels and predictions after phase j. R[j][i] evaluates
     * phase j on the test classes available after phase i.
     *
     * @return {ari, ami, f1, avgIncrementalAri, avgIncrementalAmi, avgIncrementalF1, bwtAri,
     *     bwtAmi, bwtF1}
     */
    public static double[] computeContinualMetrics(
        int[] classOrder, int[][] phaseTruth, int[][] phasePredictions) {
        final int count = classOrder.length;
        final double[][] rAri = new double[count][count];
        final double[][] rAmi = new double[count][count];
        final double[][] classF1 = new double[count][count];
        for (double[][] matrix : new double[][][] {rAri, rAmi, classF1}) {
            for (double[] row : matrix) {
                Arrays.fill(row, Double.NaN);
            }
        }
        for (int phase = 0; phase < count; ++phase) {
            final int[] truth = phaseTruth[phase];
            final int[] prediction = phasePredictions[phase];
            final double[] f1 =
                matchedClassF1(truth, prediction, Arrays.copyOf(classOrder, phase + 1));
            System.arraycopy(f1, 0, classF1[phase], 0, phase + 1);
            for (int prefix = 1; prefix <= phase; ++prefix) {
                final List<Integer> includedTruth = new ArrayList<>();
                final List<Integer> includedPrediction = new ArrayList<>();
                for (int n = 0; n < truth.length; ++n) {
                    for (int c = 0; c <= prefix; ++c) {
                        if (truth[n] == classOrder[c]) {
                            includedTruth.add(truth[n]);
                            includedPrediction.add(prediction[n]);
                            break;
                        }
                    }
                }
                final int[] t = includedTruth.stream().mapToInt(Integer::intValue).toArray();
                final int[] p = includedPrediction.stream().mapToInt(Integer::intValue).toArray();
                rAri[phase][prefix] = adjustedRandScore(t, p);
                rAmi[phase][prefix] = adjustedMutualInfoScore(t, p);
            }
        }
        final List<Double> diagAri = new ArrayList<>();
        final List<Double> diagAmi = new ArrayList<>();
        final List<Double> diagF1 = new ArrayList<>();
        final List<Double> bwtAri = new ArrayList<>();
        final List<Double> bwtAmi = new ArrayList<>();
        final List<Double> bwtF1 = new ArrayList<>();
        for (int phase = 1; phase < count; ++phase) {
            diagAri.add(rAri[phase][phase]);
            diagAmi.add(rAmi[phase][phase]);
            diagF1.add(mean(Arrays.copyOf(classF1[phase], phase + 1)));
        }
        for (int phase = 1; phase + 1 < count; ++phase) {
            bwtAri.add(rAri[count - 1][phase] - rAri[phase][phase]);
            bwtAmi.add(rAmi[count - 1][phase] - rAmi[phase][phase]);
        }
        for (int c = 0; c + 1 < count; ++c) {
            bwtF1.add(classF1[count - 1][c] - classF1[c][c]);
        }
        return new double[] {
            rAri[count - 1][count - 1],
            rAmi[count - 1][count - 1],
            mean(classF1[count - 1]),
            mean(diagAri),
            mean(diagAmi),
            mean(diagF1),
            count >= 3 ? mean(bwtAri) : Double.NaN,
            count >= 3 ? mean(bwtAmi) : Double.NaN,
            mean(bwtF1)};
    }
}
