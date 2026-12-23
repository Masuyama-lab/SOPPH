// Copyright (c) 2025-2026 Naoki Masuyama
// SPDX-License-Identifier: MIT

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * SOPPH: Self-Organizing Prototypes with cluster extraction via Persistent Homology.
 *
 * <pre>
 *     SOPPH model = new SOPPH();          // a new model, with no hyperparameter to set
 *     model.fit(X);                       // learn the rows of X one at a time, in order
 *     int[] labels = model.predict(Y);    // cluster label of every row of Y
 * </pre>
 *
 * <p>X and Y are {@code double[][]}, one row per sample. fit can be called again with new samples.
 * The model keeps learning from where it stopped, so a data stream can be given chunk by chunk.
 * fitPredict(X) is fit(X) followed by predict(X).
 *
 * <pre>
 * How it works (one sample x at a time, in the notation of the paper)
 *   Distance      d(x, y)^2 = sum_f (x_f - y_f)^2 / a_f^(2 gamma), where a_f is the mean absolute
 *                 deviation of the nodes from their median in feature f and
 *                 gamma = max(1 - CV^-2, 0) with the coefficient of variation CV of {a_f}.
 *   Merge cost    Merging nodes i and j with supports M_i and M_j costs
 *                   Delta_Ward(i, j) = M_i M_j / (M_i + M_j) d(y_i, y_j)^2.
 *   Node learning s1 and s2 are the nearest and second-nearest nodes. x is a node of support one.
 *                   Delta_Ward(x, s1) &lt;= R^2 : y_s1 moves to the mean of its samples, M_s1 and
 *                                              the competition count E_comp(s1, s2) grow by one,
 *                                              and the removal below is checked.
 *                   Delta_Ward(x, s1) &gt;  R^2 : x becomes a new node.
 *                 The position of the updated or new node joins the history H of the latest
 *                 2 Lambda positions. The samples are not stored.
 *   Removal       A node takes part in a sample as s1 or s2. t_birth, t_win, and t_active are the
 *                 times of its creation, last win (as s1), and last participation. The removal
 *                 runs when, before the update, t_active &gt; t_win for s1, t_active &gt; t_birth for
 *                 s2, and the two t_active differ. t_ref is the smaller of the two.
 *                   Dormant      nodes with t_active &lt; t_ref and
 *                                t - t_active &gt; t_active - t_birth at the current time t.
 *                   Deletion     dormant nodes of support one are deleted. The steps below run
 *                                only when a node is deleted.
 *                   Absorption   dormant noncandidate nodes with M = t_win - t_birth + 1 join the
 *                                candidate node with the smallest merge cost.
 *                   Merging      the remaining dormant nodes merge in pairs that select each
 *                                other by the smallest merge cost among all nodes.
 *                 Candidate nodes are the nodes whose support is at least the upper median of
 *                 the supports greater than one.
 *   Recalculation Every Lambda samples, from the nodes and H:
 *                   Lambda       the positions are taken from the newest up to the first repeated
 *                                one. The overlap of position i is
 *                                o_i = max(0, 1 - d_near_i / mean(d_near)), where d_near_i is the
 *                                distance to the nearest newer position, and o_1 = 1. Lambda is
 *                                the largest number of positions before the sum of o_i o_j over
 *                                their pairs reaches the number of positions, or all of them when
 *                                the sum does not reach it or R is infinite.
 *                   R            the mean edge length of the minimum spanning tree of these
 *                                Lambda positions.
 *                   Merging      two candidate nodes with E_comp &gt; 0 and Delta_Ward &lt;= R^2 merge
 *                                when the merge cost is the smallest for both.
 *                 The previous values remain when the new Lambda is below two, or when it is the
 *                 whole history and does not exceed the current Lambda.
 *   Extraction    1. Local groups: candidate nodes that are mutual k nearest neighbors with
 *                    E_comp &gt; 0 are linked, k = ceil(sqrt(log(number of candidate nodes))). The
 *                    links are added in descending order of support, and each resulting group
 *                    has one peak of support.
 *                 2. Persistence: each local group and each noncandidate node is a vertex of
 *                    support M_v and external competition count E_v, with the height
 *                    h_v = sqrt(max(M_v, E_v) (M_v + E_v)). The vertices are joined into a
 *                    maximum spanning forest on the competition counts. An edge of count h_join
 *                    between two components with local groups has the persistence
 *                    rho = 1 - h_join / h_low, where h_low is the lower peak height of the two.
 *                 3. Cut: the merge costs at each level of persistence are summed and multiplied
 *                    by rho. The N_level = ceil(exp(entropy of their shares)) most persistent
 *                    levels are cut. The components with a local group are the clusters.
 *   Prediction    A sample gets the label of its nearest labeled node.
 *
 * Accessors (read only)
 *   getNodes()            [K x d] y_k, positions of the nodes in the original feature space
 *   getSupport()          [K] M_k, number of samples represented by every node
 *   getEdgeCounts()       [E x 3] rows (i, j, count), i &lt; j, E_comp, competition counts
 *   getNumNodes()         K, the number of nodes
 *   getWindowSize()       Lambda, current recalculation interval
 *   getAdmissionRadius()  R, the square root of the threshold on the merge cost
 *   getMetric()           [d] a_f^gamma, current feature scales of the distance
 *   getNumActiveNodes()   number of nodes with a cluster label, set by predict
 *   getNumClusters()      C, the number of clusters, set by predict
 *
 * Network size (the three counts printed by the main programs)
 *   all nodes      getNumNodes()
 *   active nodes   getNumActiveNodes() after predict
 *   clusters       getNumClusters() after predict
 * </pre>
 *
 * <p>predict returns cluster labels that start at 0.
 *
 * <p>The constants and rules are the values used in the paper.
 *
 * <p>Requires JDK 11 or later and no other library.
 */
public class SOPPH {
    /** Initial Lambda. */
    public static final int INITIAL_WINDOW = 2;

    private static final double INF = Double.POSITIVE_INFINITY;

    private int dimension = 0;
    private int size = 0; // K
    private double[][] nodes = new double[0][];
    private double[] support = new double[0];
    private long[] birth = new long[0]; // seen when the node was created
    private long[] lastWin = new long[0]; // seen when the node last won
    private long[] lastRunnerUp = new long[0]; // seen when last runner-up, 0 if never
    private TreeMap<Long, Long> edges = new TreeMap<>(); // key i * 2^32 + j, i < j
    private int windowSize = INITIAL_WINDOW;
    private double admissionRadius = INF;
    private double[] metric = null;
    private double[] weights = null; // 1 / s^2
    // history H, the newest 2 Lambda winner positions
    private final ArrayDeque<double[]> buffer = new ArrayDeque<>();
    private int sinceCalibration = 0; // samples learned since the last recalculation
    private long seen = 0; // number of samples learned so far
    private int winner = -1; // node that took the last sample
    private int numActiveNodes = 0;
    private int numClusters = 0;

    // ---------------------------------------------------------------------------------------------
    // Learning and prediction
    // ---------------------------------------------------------------------------------------------

    /** Learn the rows of X one at a time, in the given order. */
    public SOPPH fit(double[][] X) {
        for (double[] x : X) {
            if (metric == null) {
                dimension = x.length;
                metric = new double[dimension];
                weights = new double[dimension];
                Arrays.fill(metric, 1.0);
                Arrays.fill(weights, 1.0);
            } else if (x.length != dimension) {
                throw new IllegalArgumentException("SOPPH: all samples must have the same length");
            }
            learn(x);
            buffer.addLast(nodes[winner].clone());
            while (buffer.size() > 2 * windowSize) {
                buffer.pollFirst();
            }
            sinceCalibration += 1;
            if (sinceCalibration >= windowSize) {
                calibrate();
            }
        }
        return this;
    }

    /** Cluster label of every row of X, from its nearest labelled node. */
    public int[] predict(double[][] X) {
        final int[] labels = extractClusters();
        final List<Integer> active = new ArrayList<>();
        for (int k = 0; k < size; ++k) {
            if (labels[k] >= 0) {
                active.add(k);
            }
        }
        final int[] result = new int[X.length];
        for (int n = 0; n < X.length; ++n) {
            double best = INF;
            int nearest = active.get(0);
            for (int k : active) {
                double distance = 0.0;
                for (int f = 0; f < dimension; ++f) {
                    final double q = X[n][f] / metric[f] - nodes[k][f] / metric[f];
                    distance += q * q;
                }
                if (distance < best) {
                    best = distance;
                    nearest = k;
                }
            }
            result[n] = labels[nearest];
        }
        return result;
    }

    /** fit(X) followed by predict(X). */
    public int[] fitPredict(double[][] X) {
        fit(X);
        return predict(X);
    }

    public double[][] getNodes() {
        final double[][] copy = new double[size][];
        for (int k = 0; k < size; ++k) {
            copy[k] = nodes[k].clone();
        }
        return copy;
    }

    public double[] getSupport() {
        return Arrays.copyOf(support, size);
    }

    public long[][] getEdgeCounts() {
        final long[][] result = new long[edges.size()][];
        int e = 0;
        for (Map.Entry<Long, Long> edge : edges.entrySet()) {
            result[e++] = new long[] {first(edge.getKey()), second(edge.getKey()), edge.getValue()};
        }
        return result;
    }

    public int getNumNodes() {
        return size;
    }

    public int getWindowSize() {
        return windowSize;
    }

    public double getAdmissionRadius() {
        return admissionRadius;
    }

    public double[] getMetric() {
        return metric == null ? null : metric.clone();
    }

    public int getNumActiveNodes() {
        return numActiveNodes;
    }

    public int getNumClusters() {
        return numClusters;
    }

    // ---------------------------------------------------------------------------------------------
    // Edge keys
    // ---------------------------------------------------------------------------------------------

    private static long key(int a, int b) {
        return a < b ? ((long) a << 32) | b : ((long) b << 32) | a;
    }

    private static int first(long key) {
        return (int) (key >>> 32);
    }

    private static int second(long key) {
        return (int) (key & 0xffffffffL);
    }

    // ---------------------------------------------------------------------------------------------
    // Metric, window and admission radius
    // ---------------------------------------------------------------------------------------------

    /** Squared distance between a and b with feature weights w = 1 / s^2. */
    private static double weightedSquaredDistance(double[] a, double[] b, double[] w) {
        double total = 0.0;
        for (int f = 0; f < a.length; ++f) {
            final double d = a[f] - b[f];
            total += w[f] * d * d;
        }
        return total;
    }

    /** Feature weights 1 / s^2 of the scales s. */
    private static double[] inverseSquares(double[] scale) {
        final double[] w = new double[scale.length];
        for (int f = 0; f < scale.length; ++f) {
            w[f] = 1.0 / (scale[f] * scale[f]);
        }
        return w;
    }

    /** Squared distance between a and b, each feature divided by its scale. */
    private static double squaredDistance(double[] a, double[] b, double[] scale) {
        double total = 0.0;
        for (int f = 0; f < a.length; ++f) {
            final double q = (a[f] - b[f]) / scale[f];
            total += q * q;
        }
        return total;
    }

    /** Ward cost of merging supports n and m at the given squared distance. */
    private static double ward(double n, double m, double squared) {
        return n * m / (n + m) * squared;
    }

    /** Adaptively powered mean absolute deviations of the points from their median. */
    private static double[] featureMetric(double[][] points, int count) {
        final int dimension = points[0].length;
        final double[] robust = new double[dimension];
        final double[] column = new double[count];
        for (int f = 0; f < dimension; ++f) {
            for (int n = 0; n < count; ++n) {
                column[n] = points[n][f];
            }
            Arrays.sort(column);
            final double median = count % 2 == 1
                ? column[count / 2]
                : 0.5 * (column[count / 2 - 1] + column[count / 2]);
            double deviation = 0.0;
            for (int n = 0; n < count; ++n) {
                deviation += Math.abs(points[n][f] - median);
            }
            deviation /= count;
            robust[f] = deviation > 0.0 ? deviation : 1.0;
        }
        double mean = 0.0;
        for (double r : robust) {
            mean += r;
        }
        mean /= dimension;
        double variance = 0.0;
        for (double r : robust) {
            variance += (r - mean) * (r - mean);
        }
        variance /= dimension;
        final double cv2 = variance / (mean * mean);
        final double gamma = cv2 > 0.0 ? Math.max(1.0 - 1.0 / cv2, 0.0) : 0.0;
        for (int f = 0; f < dimension; ++f) {
            robust[f] = Math.pow(robust[f], gamma);
        }
        return robust;
    }

    /**
     * Window length over newest-first positions with the given distance matrix. The positions
     * before the first repeated position are used. With a finite positive radius, the window ends
     * just before the sum of o_i o_j over its pairs reaches its length.
     */
    private static int windowLength(double[][] distances, double radius) {
        int length = distances.length;
        search:
        for (int i = 1; i < length; ++i) {
            for (int j = 0; j < i; ++j) {
                if (distances[i][j] == 0.0) {
                    length = i;
                    break search;
                }
            }
        }
        if (length < 2 || !(radius > 0.0 && radius < INF)) {
            return length;
        }
        final double[] gaps = new double[length];
        double mean = 0.0;
        for (int i = 1; i < length; ++i) {
            gaps[i] = INF;
            for (int j = 0; j < i; ++j) {
                gaps[i] = Math.min(gaps[i], distances[i][j]);
            }
            mean += gaps[i];
        }
        mean /= length - 1;
        double prefix = 1.0; // o_1 + ... + o_m
        double pairs = 0.0; // sum of o_i o_j over the pairs of the first m + 1 positions
        for (int m = 1; m < length; ++m) {
            final double overlap = Math.max(1.0 - gaps[m] / mean, 0.0);
            pairs += overlap * prefix;
            prefix += overlap;
            if (pairs >= m + 1) {
                return m;
            }
        }
        return length;
    }

    /**
     * Mean edge length of the minimum spanning tree (Prim) of the first count points, the mean
     * death time of 0-dim PH.
     */
    private static double meanTreeEdge(double[][] distances, int count) {
        final double[] nearest = Arrays.copyOf(distances[0], count);
        final boolean[] reached = new boolean[count];
        reached[0] = true;
        double total = 0.0;
        for (int step = 0; step + 1 < count; ++step) {
            int point = -1;
            for (int i = 0; i < count; ++i) {
                if (!reached[i] && (point < 0 || nearest[i] < nearest[point])) {
                    point = i;
                }
            }
            total += nearest[point];
            reached[point] = true;
            for (int i = 0; i < count; ++i) {
                nearest[i] = Math.min(nearest[i], distances[point][i]);
            }
        }
        return total / (count - 1);
    }

    // ---------------------------------------------------------------------------------------------
    // One sample: winner search, new node or update, removal of dormant nodes
    // ---------------------------------------------------------------------------------------------

    /** Add a node when the Ward increase exceeds R^2, otherwise update the winner. */
    private void learn(double[] sample) {
        seen += 1;
        final int count = size;
        if (count == 0) {
            addNode(sample);
            winner = 0;
            return;
        }
        final double[] distances = new double[count];
        int best = 0;
        for (int k = 0; k < count; ++k) {
            distances[k] = weightedSquaredDistance(sample, nodes[k], weights);
            if (distances[k] < distances[best]) {
                best = k;
            }
        }
        if (ward(support[best], 1.0, distances[best]) > admissionRadius * admissionRadius) {
            addNode(sample);
            winner = count;
            return;
        }
        winner = best;
        final long previousWin = lastWin[best];
        lastWin[best] = seen;
        support[best] += 1.0;
        final double step = 1.0 / support[best];
        for (int f = 0; f < dimension; ++f) {
            nodes[best][f] += step * (sample[f] - nodes[best][f]);
        }
        if (count < 2) {
            return;
        }
        distances[best] = INF;
        int runnerUp = 0;
        for (int k = 1; k < count; ++k) {
            if (distances[k] < distances[runnerUp]) {
                runnerUp = k;
            }
        }
        edges.merge(key(best, runnerUp), 1L, Long::sum);
        review(best, runnerUp, previousWin);
    }

    /** Append the sample as a node of support one. */
    private void addNode(double[] sample) {
        if (size == nodes.length) {
            final int capacity = Math.max(16, 2 * size);
            nodes = Arrays.copyOf(nodes, capacity);
            support = Arrays.copyOf(support, capacity);
            birth = Arrays.copyOf(birth, capacity);
            lastWin = Arrays.copyOf(lastWin, capacity);
            lastRunnerUp = Arrays.copyOf(lastRunnerUp, capacity);
        }
        nodes[size] = sample.clone();
        support[size] = 1.0;
        birth[size] = seen;
        lastWin[size] = seen;
        lastRunnerUp[size] = 0;
        size += 1;
    }

    /** Delete dormant singletons. If any, absorb dormant one-run nodes and merge pairs. */
    private void review(int best, int runnerUp, long previousWin) {
        final long u = lastRunnerUp[best];
        final long v = Math.max(lastRunnerUp[runnerUp], lastWin[runnerUp]);
        lastRunnerUp[runnerUp] = seen;
        if (u <= previousWin || v == birth[runnerUp] || u == v) {
            return;
        }
        final long earliest = Math.min(u, v);
        boolean[] dormant = new boolean[size];
        final boolean[] keep = new boolean[size];
        boolean anySingle = false;
        int beforeWinner = 0;
        for (int k = 0; k < size; ++k) {
            final long last = Math.max(lastWin[k], lastRunnerUp[k]);
            dormant[k] = last < earliest && seen - last > last - birth[k];
            final boolean single = dormant[k] && support[k] == 1.0;
            keep[k] = !single;
            anySingle |= single;
            if (single && k < winner) {
                beforeWinner += 1;
            }
        }
        if (!anySingle) {
            return;
        }
        winner -= beforeWinner;
        forget(keep);
        dormant = select(dormant, keep);
        final boolean[] candidate = candidateMask();
        if (candidate == null) {
            return;
        }
        final int count = size;
        final boolean[] oneRun = new boolean[count];
        final List<Integer> source = new ArrayList<>();
        final List<Integer> recipients = new ArrayList<>();
        for (int k = 0; k < count; ++k) {
            oneRun[k] = dormant[k] && !candidate[k] && support[k] == lastWin[k] - birth[k] + 1;
            if (oneRun[k]) {
                source.add(k);
            }
            if (candidate[k]) {
                recipients.add(k);
            }
        }
        if (!source.isEmpty()) {
            final int[] rows = toArray(source);
            final int[] columns = toArray(recipients);
            final int[] choice = new int[rows.length];
            wardChoice(rows, columns, choice, new double[rows.length]);
            final int[] target = new int[rows.length];
            for (int i = 0; i < rows.length; ++i) {
                target[i] = columns[choice[i]];
            }
            join(rows, target);
            final boolean[] retained = new boolean[count];
            for (int k = 0; k < count; ++k) {
                retained[k] = !oneRun[k];
            }
            dormant = select(dormant, retained);
        }
        int numDormant = 0;
        for (boolean d : dormant) {
            numDormant += d ? 1 : 0;
        }
        if (numDormant >= 2) {
            mergeDormantPairs(dormant);
        }
    }

    /** Merge dormant pairs that are each other's Ward-cheapest partner among all nodes. */
    private void mergeDormantPairs(boolean[] dormant) {
        final List<Integer> restList = new ArrayList<>();
        final List<Integer> othersList = new ArrayList<>();
        for (int k = 0; k < dormant.length; ++k) {
            (dormant[k] ? restList : othersList).add(k);
        }
        final int[] rest = toArray(restList);
        final int[] others = toArray(othersList);
        final int count = rest.length;
        final double[][] costMatrix = new double[count][count];
        for (int i = 0; i < count; ++i) {
            costMatrix[i][i] = INF;
            for (int j = i + 1; j < count; ++j) {
                final double squared =
                    weightedSquaredDistance(nodes[rest[i]], nodes[rest[j]], weights);
                final double cost = ward(support[rest[i]], support[rest[j]], squared);
                costMatrix[i][j] = cost;
                costMatrix[j][i] = cost;
            }
        }
        final int[] partner = new int[count];
        final double[] cost = new double[count];
        for (int i = 0; i < count; ++i) {
            int best = 0;
            for (int j = 1; j < count; ++j) {
                if (costMatrix[i][j] < costMatrix[i][best]) {
                    best = j;
                }
            }
            partner[i] = best;
            cost[i] = costMatrix[i][best];
        }
        List<Integer> keep = new ArrayList<>();
        List<Integer> drop = new ArrayList<>();
        for (int i = 0; i < count; ++i) {
            if (i < partner[i] && partner[partner[i]] == i) {
                keep.add(i);
                drop.add(partner[i]);
            }
        }
        if (others.length > 0) {
            for (int end = 0; end < 2; ++end) {
                final List<Integer> own = end == 0 ? keep : drop;
                final List<Integer> mate = end == 0 ? drop : keep;
                final int[] rows = new int[own.size()];
                for (int i = 0; i < rows.length; ++i) {
                    rows[i] = rest[own.get(i)];
                }
                final int[] rival = new int[rows.length];
                final double[] rivalCost = new double[rows.length];
                wardChoice(rows, others, rival, rivalCost);
                final List<Integer> newKeep = new ArrayList<>();
                final List<Integer> newDrop = new ArrayList<>();
                for (int i = 0; i < rows.length; ++i) {
                    final double ownCost = cost[own.get(i)];
                    if (ownCost < rivalCost[i]
                        || (ownCost == rivalCost[i] && rest[mate.get(i)] < others[rival[i]])) {
                        newKeep.add(keep.get(i));
                        newDrop.add(drop.get(i));
                    }
                }
                keep = newKeep;
                drop = newDrop;
            }
        }
        if (!keep.isEmpty()) {
            final int[] source = new int[keep.size()];
            final int[] target = new int[keep.size()];
            for (int i = 0; i < keep.size(); ++i) {
                source[i] = rest[drop.get(i)];
                target[i] = rest[keep.get(i)];
            }
            join(source, target);
        }
    }

    /** Ward-cheapest column of every row except itself, and its cost; lowest index on ties. */
    private void wardChoice(int[] rows, int[] columns, int[] choice, double[] cost) {
        for (int i = 0; i < rows.length; ++i) {
            final int row = rows[i];
            choice[i] = 0;
            cost[i] = INF;
            for (int j = 0; j < columns.length; ++j) {
                final int column = columns[j];
                final double value = row == column
                    ? INF
                    : ward(support[row], support[column],
                        weightedSquaredDistance(nodes[row], nodes[column], weights));
                if (j == 0 || value < cost[i]) {
                    choice[i] = j;
                    cost[i] = value;
                }
            }
        }
    }

    /** Absorb the sources into the targets and keep the index of the winner. */
    private void join(int[] source, int[] target) {
        int beforeWinner = 0;
        for (int s : source) {
            beforeWinner += s < winner ? 1 : 0;
        }
        winner -= beforeWinner;
        absorbNodes(source, target);
    }

    // ---------------------------------------------------------------------------------------------
    // Recalculation every Lambda samples
    // ---------------------------------------------------------------------------------------------

    /** Recalculate Lambda, the feature scales and R, then merge candidate pairs. */
    private void calibrate() {
        sinceCalibration = 0;
        final int current = windowSize;
        final double[] scale = featureMetric(nodes, size);
        final double[] scaleWeights = inverseSquares(scale);
        final int count = Math.min(buffer.size(), 2 * current);
        final double[][] recent = new double[count][];
        final Iterator<double[]> newest = buffer.descendingIterator();
        for (int i = 0; i < count; ++i) {
            recent[i] = newest.next();
        }
        final double[][] distances = new double[count][count];
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < i; ++j) {
                final double d =
                    Math.sqrt(weightedSquaredDistance(recent[i], recent[j], scaleWeights));
                distances[i][j] = d;
                distances[j][i] = d;
            }
        }
        final int length = windowLength(distances, admissionRadius);
        if (length < 2 || (length == count && length <= current)) {
            return;
        }
        windowSize = length;
        admissionRadius = meanTreeEdge(distances, length);
        metric = scale;
        weights = scaleWeights;
        mergeCandidates();
    }

    /**
     * True for the nodes whose support reaches the upper median of supports above one, or
     * null when no support is above one.
     */
    private boolean[] candidateMask() {
        int numMature = 0;
        for (int k = 0; k < size; ++k) {
            numMature += support[k] > 1.0 ? 1 : 0;
        }
        if (numMature == 0) {
            return null;
        }
        final double[] mature = new double[numMature];
        int m = 0;
        for (int k = 0; k < size; ++k) {
            if (support[k] > 1.0) {
                mature[m++] = support[k];
            }
        }
        Arrays.sort(mature);
        final double threshold = mature[numMature / 2];
        final boolean[] candidate = new boolean[size];
        for (int k = 0; k < size; ++k) {
            candidate[k] = support[k] >= threshold;
        }
        return candidate;
    }

    /** Merge reciprocal Ward-cheapest candidate pairs that share an edge, at cost &lt;= R^2. */
    private void mergeCandidates() {
        if (edges.isEmpty()) {
            return;
        }
        final boolean[] candidate = candidateMask();
        if (candidate == null) {
            return;
        }
        final double limit = admissionRadius * admissionRadius;
        final List<int[]> pairs = new ArrayList<>();
        final List<Double> costs = new ArrayList<>();
        for (long edge : edges.keySet()) {
            final int a = first(edge);
            final int b = second(edge);
            if (!candidate[a] || !candidate[b]) {
                continue;
            }
            final double cost =
                ward(support[a], support[b], squaredDistance(nodes[a], nodes[b], metric));
            if (cost <= limit) {
                pairs.add(new int[] {a, b});
                costs.add(cost);
            }
        }
        if (pairs.isEmpty()) {
            return;
        }
        final double[] best = new double[size];
        Arrays.fill(best, INF);
        for (int e = 0; e < pairs.size(); ++e) {
            for (int end : pairs.get(e)) {
                best[end] = Math.min(best[end], costs.get(e));
            }
        }
        // among equally cheap partners, the lowest index is taken
        final int[] partner = new int[size];
        Arrays.fill(partner, size);
        for (int e = 0; e < pairs.size(); ++e) {
            final int a = pairs.get(e)[0];
            final int b = pairs.get(e)[1];
            if (costs.get(e) == best[a]) {
                partner[a] = Math.min(partner[a], b);
            }
            if (costs.get(e) == best[b]) {
                partner[b] = Math.min(partner[b], a);
            }
        }
        final List<Integer> source = new ArrayList<>();
        final List<Integer> target = new ArrayList<>();
        for (int low = 0; low < size; ++low) {
            final int high = partner[low];
            if (high < size && high > low && partner[high] == low) {
                source.add(high);
                target.add(low);
            }
        }
        if (!source.isEmpty()) {
            absorbNodes(toArray(source), toArray(target));
        }
    }

    /**
     * Merge the sources into the targets: support-weighted mean, summed support and edges. A
     * merged node keeps the earliest birth and the latest win and runner-up times.
     */
    private void absorbNodes(int[] source, int[] target) {
        final double[] mass = Arrays.copyOf(support, size);
        final double[][] moment = new double[size][];
        for (int i = 0; i < source.length; ++i) {
            final int s = source[i];
            final int t = target[i];
            birth[t] = Math.min(birth[t], birth[s]);
            lastWin[t] = Math.max(lastWin[t], lastWin[s]);
            lastRunnerUp[t] = Math.max(lastRunnerUp[t], lastRunnerUp[s]);
            mass[t] += support[s];
            if (moment[t] == null) {
                moment[t] = new double[dimension];
            }
            for (int f = 0; f < dimension; ++f) {
                moment[t][f] += support[s] * nodes[s][f];
            }
        }
        for (int t = 0; t < size; ++t) {
            if (moment[t] != null) {
                for (int f = 0; f < dimension; ++f) {
                    nodes[t][f] = (support[t] * nodes[t][f] + moment[t][f]) / mass[t];
                }
            }
        }
        System.arraycopy(mass, 0, support, 0, size);
        final boolean[] keep = new boolean[size];
        Arrays.fill(keep, true);
        final int[] representative = new int[size];
        for (int k = 0; k < size; ++k) {
            representative[k] = k;
        }
        for (int i = 0; i < source.length; ++i) {
            keep[source[i]] = false;
            representative[source[i]] = target[i];
        }
        final int[] index = newIndices(keep);
        final TreeMap<Long, Long> merged = new TreeMap<>();
        for (Map.Entry<Long, Long> edge : edges.entrySet()) {
            final int a = index[representative[first(edge.getKey())]];
            final int b = index[representative[second(edge.getKey())]];
            if (a != b) {
                merged.merge(key(a, b), edge.getValue(), Long::sum);
            }
        }
        edges = merged;
        retainNodes(keep);
    }

    /** Delete the nodes not in keep together with their edges. */
    private void forget(boolean[] keep) {
        final int[] index = newIndices(keep);
        final TreeMap<Long, Long> kept = new TreeMap<>();
        for (Map.Entry<Long, Long> edge : edges.entrySet()) {
            final int a = first(edge.getKey());
            final int b = second(edge.getKey());
            if (keep[a] && keep[b]) {
                kept.put(key(index[a], index[b]), edge.getValue());
            }
        }
        edges = kept;
        retainNodes(keep);
    }

    /** Index of every node after the nodes not in keep are removed. */
    private static int[] newIndices(boolean[] keep) {
        final int[] index = new int[keep.length];
        int next = -1;
        for (int k = 0; k < keep.length; ++k) {
            next += keep[k] ? 1 : 0;
            index[k] = next;
        }
        return index;
    }

    /** Entries of values whose flag in keep is true, in their order. */
    private static boolean[] select(boolean[] values, boolean[] keep) {
        int count = 0;
        for (boolean k : keep) {
            count += k ? 1 : 0;
        }
        final boolean[] kept = new boolean[count];
        int next = 0;
        for (int k = 0; k < keep.length; ++k) {
            if (keep[k]) {
                kept[next++] = values[k];
            }
        }
        return kept;
    }

    /** Keep the nodes in keep, in their order. */
    private void retainNodes(boolean[] keep) {
        int next = 0;
        for (int k = 0; k < size; ++k) {
            if (keep[k]) {
                nodes[next] = nodes[k];
                support[next] = support[k];
                birth[next] = birth[k];
                lastWin[next] = lastWin[k];
                lastRunnerUp[next] = lastRunnerUp[k];
                next += 1;
            }
        }
        for (int k = next; k < size; ++k) {
            nodes[k] = null;
        }
        size = next;
    }

    private static int[] toArray(List<Integer> values) {
        final int[] result = new int[values.size()];
        for (int i = 0; i < result.length; ++i) {
            result[i] = values.get(i);
        }
        return result;
    }

    // ---------------------------------------------------------------------------------------------
    // Cluster extraction by persistent homology
    // ---------------------------------------------------------------------------------------------

    /** Cluster label of every node, -1 for the nodes that reach no group. */
    private int[] extractClusters() {
        if (size == 0) {
            throw new IllegalStateException(
                "SOPPH: call fit with at least one sample before predict");
        }
        final boolean[] candidate = candidateMask();
        if (candidate == null) {
            throw new IllegalStateException(
                "SOPPH: cluster extraction requires a node with support greater than one");
        }
        final List<Integer> candidateList = new ArrayList<>();
        for (int k = 0; k < size; ++k) {
            if (candidate[k]) {
                candidateList.add(k);
            }
        }
        final int[] candidates = toArray(candidateList);
        final boolean[][] graph = candidateGraph(candidates);
        final int[] groups = localPhGroups(candidates, graph);
        final int[] groupOf = new int[size];
        Arrays.fill(groupOf, -1);
        int groupCount = 0;
        for (int i = 0; i < candidates.length; ++i) {
            groupOf[candidates[i]] = groups[i];
            groupCount = Math.max(groupCount, groups[i] + 1);
        }
        final int[] labels = integrateGroups(groupOf, groupCount);
        numActiveNodes = 0;
        numClusters = 0;
        for (int label : labels) {
            numActiveNodes += label >= 0 ? 1 : 0;
            numClusters = Math.max(numClusters, label + 1);
        }
        return labels;
    }

    /**
     * Reciprocal nearest neighbours among the candidates that share a competition edge. The
     * neighbourhood is the k nearest with k = ceil(sqrt(log n)).
     */
    private boolean[][] candidateGraph(int[] candidates) {
        final int count = candidates.length;
        final int k = Math.min(count, (int) Math.ceil(Math.sqrt(Math.log(count))));
        final boolean[][] knn = new boolean[count][count];
        final double[] distances = new double[count];
        final Integer[] order = new Integer[count];
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < count; ++j) {
                distances[j] = i == j
                    ? INF
                    : weightedSquaredDistance(
                        nodes[candidates[i]], nodes[candidates[j]], weights);
                order[j] = j;
            }
            // stable sort: equal distances keep the order of the indices
            Arrays.sort(order, Comparator.comparingDouble(j -> distances[j]));
            for (int n = 0; n < k; ++n) {
                knn[i][order[n]] = true;
            }
        }
        final HashMap<Integer, Integer> position = new HashMap<>();
        for (int i = 0; i < count; ++i) {
            position.put(candidates[i], i);
        }
        final boolean[][] graph = new boolean[count][count];
        for (long edge : edges.keySet()) {
            final Integer i = position.get(first(edge));
            final Integer j = position.get(second(edge));
            if (i != null && j != null) {
                final boolean mutual = knn[i][j] && knn[j][i];
                graph[i][j] = mutual;
                graph[j][i] = mutual;
            }
        }
        return graph;
    }

    private static int find(int[] root, int vertex) {
        while (root[vertex] != vertex) {
            root[vertex] = root[root[vertex]];
            vertex = root[vertex];
        }
        return vertex;
    }

    /**
     * Group the candidates around support peaks (superlevel-set PH of support). Edges are added
     * from the highest to the lowest level. Two components join unless both peaks lie above the
     * edge level. Equal-height plateaus join, and isolated candidates form their own groups.
     * Groups are numbered in the order of the indices of their peaks.
     */
    private int[] localPhGroups(int[] candidates, boolean[][] adjacent) {
        final int count = candidates.length;
        final double[] height = new double[count];
        for (int i = 0; i < count; ++i) {
            height[i] = support[candidates[i]];
        }
        final List<double[]> edgeList = new ArrayList<>(); // (level, length, a, b)
        for (int a = 0; a < count; ++a) {
            for (int b = a + 1; b < count; ++b) {
                if (adjacent[a][b]) {
                    final double length = Math.sqrt(
                        squaredDistance(nodes[candidates[a]], nodes[candidates[b]],
                            metric));
                    edgeList.add(new double[] {Math.min(height[a], height[b]), length, a, b});
                }
            }
        }
        edgeList.sort((x, y) -> {
            if (x[0] != y[0]) {
                return Double.compare(y[0], x[0]);
            }
            if (x[1] != y[1]) {
                return Double.compare(x[1], y[1]);
            }
            if (x[2] != y[2]) {
                return Double.compare(x[2], y[2]);
            }
            return Double.compare(x[3], y[3]);
        });
        final int[] root = new int[count];
        final int[] mode = new int[count];
        for (int i = 0; i < count; ++i) {
            root[i] = i;
            mode[i] = i;
        }
        for (double[] edge : edgeList) {
            final double level = edge[0];
            final int a = find(root, (int) edge[2]);
            final int b = find(root, (int) edge[3]);
            if (a == b || (height[mode[a]] > level && height[mode[b]] > level)) {
                continue;
            }
            root[b] = a;
            if (height[mode[b]] > height[mode[a]]
                || (height[mode[b]] == height[mode[a]] && mode[b] < mode[a])) {
                mode[a] = mode[b];
            }
        }
        final List<Integer> components = new ArrayList<>();
        for (int i = 0; i < count; ++i) {
            if (root[i] == i) {
                components.add(i);
            }
        }
        components.sort(Comparator.comparingInt(c -> mode[c]));
        final int[] label = new int[count];
        for (int rank = 0; rank < components.size(); ++rank) {
            label[components.get(rank)] = rank;
        }
        final int[] groups = new int[count];
        for (int i = 0; i < count; ++i) {
            groups[i] = label[find(root, i)];
        }
        return groups;
    }

    /** Effective number of the positive weights, rounded up. */
    private static int effectiveNumber(double[] weights) {
        double total = 0.0;
        for (double w : weights) {
            if (w > 0.0) {
                total += w;
            }
        }
        if (total == 0.0) {
            return 0;
        }
        double entropy = 0.0;
        for (double w : weights) {
            if (w > 0.0) {
                final double share = w / total;
                entropy -= share * Math.log(share);
            }
        }
        return (int) Math.ceil(Math.exp(entropy));
    }

    /**
     * Join the local groups into clusters and return the label of every node. Groups and
     * noncandidates are the vertices of a graph whose edges carry the competition counts across
     * their boundaries. A maximum spanning forest on these counts gives the persistence
     * rho = 1 - h_join / h_low of every split, with h_low the lower peak height and h_join the
     * edge count. The Ward gains of the splits are summed per level of persistence and weighted
     * by rho. The ceil(exp(entropy)) most persistent levels are cut. Nodes in trees with no
     * local group receive the label -1.
     */
    private int[] integrateGroups(int[] groupOf, int groupCount) {
        final int[] vertex = new int[size];
        int total = groupCount;
        for (int k = 0; k < size; ++k) {
            vertex[k] = groupOf[k] >= 0 ? groupOf[k] : total++;
        }
        final double[] mass = new double[total];
        for (int k = 0; k < size; ++k) {
            mass[vertex[k]] += support[k];
        }
        // contract the local groups and sum the competition counts across every boundary
        final TreeMap<Long, double[]> joined = new TreeMap<>(); // (flow, min length)
        for (Map.Entry<Long, Long> edge : edges.entrySet()) {
            final int a = first(edge.getKey());
            final int b = second(edge.getKey());
            final int row = vertex[a];
            final int col = vertex[b];
            if (row == col) {
                continue;
            }
            final double length = Math.sqrt(squaredDistance(nodes[a], nodes[b], metric));
            final double[] entry =
                joined.computeIfAbsent(key(row, col), x -> new double[] {0, INF});
            entry[0] += edge.getValue();
            entry[1] = Math.min(entry[1], length);
        }
        final int numEdges = joined.size();
        final int[] rows = new int[numEdges];
        final int[] cols = new int[numEdges];
        final double[] flow = new double[numEdges];
        final double[] minLength = new double[numEdges];
        int e = 0;
        for (Map.Entry<Long, double[]> entry : joined.entrySet()) {
            rows[e] = first(entry.getKey());
            cols[e] = second(entry.getKey());
            flow[e] = entry.getValue()[0];
            minLength[e] = entry.getValue()[1];
            e += 1;
        }
        // Each cross-group encounter is a win for exactly one endpoint.
        final double[] degree = new double[total];
        for (e = 0; e < numEdges; ++e) {
            degree[rows[e]] += flow[e];
            degree[cols[e]] += flow[e];
        }
        // height is h_v^2 = max(M_v, E_v) (M_v + E_v) with the support M_v and the external
        // competition count E_v. edgeHeight is h_join^2.
        final double[] height = new double[total];
        for (int v = 0; v < total; ++v) {
            height[v] = Math.max(mass[v], degree[v]) * (mass[v] + degree[v]);
        }
        final double[] edgeHeight = new double[numEdges];
        final Integer[] order = new Integer[numEdges];
        for (e = 0; e < numEdges; ++e) {
            edgeHeight[e] = flow[e] * flow[e];
            order[e] = e;
        }
        Arrays.sort(order, (x, y) -> {
            if (edgeHeight[x] != edgeHeight[y]) {
                return Double.compare(edgeHeight[y], edgeHeight[x]);
            }
            if (minLength[x] != minLength[y]) {
                return Double.compare(minLength[x], minLength[y]);
            }
            if (rows[x] != rows[y]) {
                return Integer.compare(rows[x], rows[y]);
            }
            return Integer.compare(cols[x], cols[y]);
        });
        final int[] root = new int[total];
        for (int v = 0; v < total; ++v) {
            root[v] = v;
        }
        final List<Integer> forest = new ArrayList<>();
        final double[] birthLevel = new double[numEdges];
        final boolean[] active = new boolean[total];
        for (int v = 0; v < groupCount; ++v) {
            active[v] = true;
        }
        // maximum spanning forest on the competition counts (0-dimensional PH)
        for (int edge : order) {
            final int a = find(root, rows[edge]);
            final int b = find(root, cols[edge]);
            if (a == b) {
                continue;
            }
            forest.add(edge);
            if (active[a] && active[b]) {
                birthLevel[edge] = Math.min(height[a], height[b]);
            }
            height[a] = Math.max(height[a], height[b]);
            root[b] = a;
            active[a] |= active[b];
        }
        // life is (h_low / h_join)^2, which increases with rho. Forest edges that join no two
        // groups have no birth and are contracted first.
        final double[] life = new double[numEdges];
        for (e = 0; e < numEdges; ++e) {
            life[e] = birthLevel[e] / edgeHeight[e];
        }
        for (int v = 0; v < total; ++v) {
            root[v] = v;
        }
        final List<Integer> splits = new ArrayList<>();
        for (int edge : forest) {
            if (birthLevel[edge] > 0) {
                splits.add(edge);
            } else {
                root[find(root, cols[edge])] = find(root, rows[edge]);
            }
        }
        splits.sort(Comparator.comparingDouble(x -> life[x])); // stable
        final double[] weight = new double[total];
        final double[][] moment = new double[total][dimension];
        for (int k = 0; k < size; ++k) {
            final int region = find(root, vertex[k]);
            weight[region] += support[k];
            if (groupOf[k] >= 0) {
                for (int f = 0; f < dimension; ++f) {
                    moment[region][f] += support[k] * nodes[k][f];
                }
            }
        }
        // The position of a region is the weighted mean of the candidates in its local group.
        for (int g = 0; g < groupCount; ++g) {
            final int core = find(root, g);
            final double factor = weight[core] / mass[g];
            for (int f = 0; f < dimension; ++f) {
                moment[core][f] *= factor;
            }
        }
        // Ward gains of the splits, merged in increasing persistence and summed per level
        final List<Double> levels = new ArrayList<>();
        final List<Double> gains = new ArrayList<>();
        for (int edge : splits) {
            if (levels.isEmpty() || life[edge] != levels.get(levels.size() - 1)) {
                levels.add(life[edge]);
                gains.add(0.0);
            }
            final int a = find(root, rows[edge]);
            final int b = find(root, cols[edge]);
            double squared = 0.0;
            for (int f = 0; f < dimension; ++f) {
                final double delta =
                    (moment[a][f] / weight[a] - moment[b][f] / weight[b]) / metric[f];
                squared += delta * delta;
            }
            final int last = gains.size() - 1;
            gains.set(last, gains.get(last) + ward(weight[a], weight[b], squared));
            weight[a] += weight[b];
            for (int f = 0; f < dimension; ++f) {
                moment[a][f] += moment[b][f];
            }
            root[b] = a;
        }
        // rho = 1 - 1 / sqrt(level)
        final double[] contribution = new double[levels.size()];
        for (int i = 0; i < levels.size(); ++i) {
            contribution[i] = gains.get(i) * (1.0 - 1.0 / Math.sqrt(levels.get(i)));
        }
        final int count = Math.min(levels.size(), effectiveNumber(contribution));
        final double cutoff = count > 0 ? levels.get(levels.size() - count) : INF;
        for (int v = 0; v < total; ++v) {
            root[v] = v;
        }
        for (int edge : forest) {
            if (life[edge] < cutoff) {
                root[find(root, cols[edge])] = find(root, rows[edge]);
            }
        }
        final int[] groupRoots = new int[groupCount];
        for (int g = 0; g < groupCount; ++g) {
            groupRoots[g] = find(root, g);
        }
        final int[] distinct = Arrays.stream(groupRoots).distinct().sorted().toArray();
        final int[] labels = new int[size];
        for (int k = 0; k < size; ++k) {
            final int position = Arrays.binarySearch(distinct, find(root, vertex[k]));
            labels[k] = position >= 0 ? position : -1;
        }
        return labels;
    }
}
