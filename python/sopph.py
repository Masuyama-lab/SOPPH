# Copyright (c) 2025-2026 Naoki Masuyama
# SPDX-License-Identifier: MIT

"""
SOPPH: Self-Organizing Prototypes with cluster extraction via Persistent Homology.

    model = SOPPH()              # a new model, with no hyperparameter to set
    model.fit(X)                 # learn the rows of X one at a time, in the given order
    labels = model.predict(Y)    # cluster label of every row of Y, as an array of length len(Y)

fit can be called again with new samples. The model keeps learning from where it stopped, so a
data stream can be given chunk by chunk. fit_predict(X) is fit(X) followed by predict(X).

How it works (one sample x at a time, in the notation of the paper)
  Distance      d(x, y)^2 = sum_f (x_f - y_f)^2 / a_f^(2 gamma), where a_f is the mean absolute
                deviation of the nodes from their median in feature f and
                gamma = max(1 - CV^-2, 0) with the coefficient of variation CV of {a_f}.
  Merge cost    Merging nodes i and j with supports M_i and M_j costs
                  Delta_Ward(i, j) = M_i M_j / (M_i + M_j) d(y_i, y_j)^2.
  Node learning s1 and s2 are the nearest and second-nearest nodes. x is a node of support one.
                  Delta_Ward(x, s1) <= R^2 : y_s1 moves to the mean of its samples, M_s1 and
                                             the competition count E_comp(s1, s2) grow by one,
                                             and the removal below is checked.
                  Delta_Ward(x, s1) >  R^2 : x becomes a new node.
                The position of the updated or new node joins the history H of the latest
                2 Lambda positions. The samples are not stored.
  Removal       A node takes part in a sample as s1 or s2. t_birth, t_win, and t_active are the
                times of its creation, last win (as s1), and last participation. The removal
                runs when, before the update, t_active > t_win for s1, t_active > t_birth for
                s2, and the two t_active differ. t_ref is the smaller of the two.
                  Dormant      nodes with t_active < t_ref and
                               t - t_active > t_active - t_birth at the current time t.
                  Deletion     dormant nodes of support one are deleted. The steps below run
                               only when a node is deleted.
                  Absorption   dormant noncandidate nodes with M = t_win - t_birth + 1 join the
                               candidate node with the smallest merge cost.
                  Merging      the remaining dormant nodes merge in pairs that select each
                               other by the smallest merge cost among all nodes.
                Candidate nodes are the nodes whose support is at least the upper median of
                the supports greater than one.
  Recalculation Every Lambda samples, from the nodes and H:
                  Lambda       the positions are taken from the newest up to the first repeated
                               one. The overlap of position i is
                               o_i = max(0, 1 - d_near_i / mean(d_near)), where d_near_i is the
                               distance to the nearest newer position, and o_1 = 1. Lambda is
                               the largest number of positions before the sum of o_i o_j over
                               their pairs reaches the number of positions, or all of them when
                               the sum does not reach it or R is infinite.
                  R            the mean edge length of the minimum spanning tree of these
                               Lambda positions.
                  Merging      two candidate nodes with E_comp > 0 and Delta_Ward <= R^2 merge
                               when the merge cost is the smallest for both.
                The previous values remain when the new Lambda is below two, or when it is the
                whole history and does not exceed the current Lambda.
  Extraction    1. Local groups: candidate nodes that are mutual k nearest neighbors with
                   E_comp > 0 are linked, k = ceil(sqrt(log(number of candidate nodes))). The
                   links are added in descending order of support, and each resulting group
                   has one peak of support.
                2. Persistence: each local group and each noncandidate node is a vertex of
                   support M_v and external competition count E_v, with the height
                   h_v = sqrt(max(M_v, E_v) (M_v + E_v)). The vertices are joined into a
                   maximum spanning forest on the competition counts. An edge of count h_join
                   between two components with local groups has the persistence
                   rho = 1 - h_join / h_low, where h_low is the lower peak height of the two.
                3. Cut: the merge costs at each level of persistence are summed and multiplied
                   by rho. The N_level = ceil(exp(entropy of their shares)) most persistent
                   levels are cut. The components with a local group are the clusters.
  Prediction    A sample gets the label of its nearest labeled node.

Attributes (read only)
  nodes_              [K x d] y_k, positions of the nodes in the original feature space
  support_            [K] M_k, number of samples represented by every node
  edge_counts_        dict {(i, j): count}, i < j, E_comp, competition counts of the nodes
  n_nodes_            K, the number of nodes
  window_size_        Lambda, current recalculation interval
  admission_radius_   R, the square root of the threshold on the merge cost
  metric_             [d] a_f^gamma, current feature scales of the distance
  n_active_nodes_     number of nodes with a cluster label, set by predict
  n_clusters_         C, the number of clusters, set by predict

Network size (the three counts printed by the main scripts)
  all nodes      n_nodes_
  active nodes   n_active_nodes_ after predict
  clusters       n_clusters_ after predict

The constants and rules are the values used in the paper.

Requires numpy and scipy.
"""

from itertools import chain

import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform


INITIAL_WINDOW = 2  # initial Lambda
DISTANCE_BLOCK_ROWS = 512  # rows of every block of distances computed at once


# ----------------------------------------------------------------------------------------------
# Metric, window and admission radius
# ----------------------------------------------------------------------------------------------
def _feature_metric(points):
    """Adaptively powered mean absolute deviations of the points from their median."""
    deviation = points - np.median(points, axis=0)
    np.abs(deviation, out=deviation)
    robust = deviation.mean(axis=0)
    robust = np.where(robust > 0.0, robust, 1.0)
    cv = np.std(robust) / np.mean(robust)
    cv2 = cv * cv
    gamma = max(1.0 - 1.0 / cv2, 0.0) if cv2 > 0.0 else 0.0
    return np.power(robust, gamma)


def _squared_distances(left, right, scale, out=None):
    """Squared distances between the rows of left and right, each feature divided by its scale."""
    return cdist(left, right, "sqeuclidean", w=1.0 / scale**2, out=out)


def _ward(n, m, squared_distance):
    """Ward cost of merging supports n and m at the given squared distance."""
    return n * m / (n + m) * squared_distance


def _window_length(distances, radius):
    """Window length over newest-first positions with the given distance matrix.

    The positions before the first repeated position are used. With a finite positive radius,
    the window ends just before the sum of o_i o_j over its pairs reaches its length.
    """
    repeated = np.flatnonzero(np.tril(distances == 0.0, -1).any(axis=1))
    size = int(repeated[0]) if repeated.size else distances.shape[0]
    if size < 2 or not 0.0 < radius < np.inf:
        return size
    newer = np.tri(size, k=-1, dtype=bool)
    gaps = np.where(newer, distances[:size, :size], np.inf).min(axis=1)[1:]
    overlap = np.r_[1.0, np.maximum(1.0 - gaps / gaps.mean(), 0.0)]
    # sums of o_i o_j over the pairs of the first 2, ..., size positions
    pairs = np.cumsum(overlap[1:] * np.cumsum(overlap[:-1]))
    reached = np.flatnonzero(pairs >= np.arange(2, size + 1))
    return int(reached[0]) + 1 if reached.size else size


def _mean_tree_edge(distances):
    """Mean edge length of the minimum spanning tree (Prim), the mean death time of 0-dim PH."""
    size = distances.shape[0]
    nearest = distances[0].copy()
    nearest[0] = -np.inf
    # reached points hold -inf, which is the largest value when read as an unsigned integer
    pick = nearest.view(np.uint64).argmin
    edges = np.empty(size - 1, dtype=float)
    for step in range(size - 2):
        point = pick()
        edges[step] = nearest[point]
        nearest[point] = -np.inf
        np.minimum(nearest, distances[point], out=nearest)
    edges[-1] = nearest[pick()]
    return float(np.mean(edges))


# ----------------------------------------------------------------------------------------------
# Cluster extraction by persistent homology
# ----------------------------------------------------------------------------------------------
def _mutual_knn(points, scale):
    """Reciprocal k-nearest-neighbour graph with k = ceil(sqrt(log n)), built in row blocks."""
    count = points.shape[0]
    k = int(np.ceil(np.sqrt(np.log(count))))
    knn = np.zeros((count, count), dtype=bool)
    rows = np.arange(count)
    workspace = np.empty((min(DISTANCE_BLOCK_ROWS, count), count), dtype=np.float64)
    for start in range(0, count, DISTANCE_BLOCK_ROWS):
        stop = min(start + DISTANCE_BLOCK_ROWS, count)
        distances = workspace[:stop - start]
        _squared_distances(points[start:stop], points, scale, out=distances)
        distances[np.arange(stop - start), np.arange(start, stop)] = np.inf
        nearest = np.argsort(distances, axis=1, kind="mergesort")[:, :k]
        knn[rows[start:stop, None], nearest] = True
    return knn & knn.T


def _local_ph_groups(points, support, node_ids, adjacent, scale):
    """Group the candidates around support peaks (superlevel-set PH of support).

    Edges are added from the highest to the lowest level. Two components join unless both
    peaks lie above the edge level. Equal-height plateaus join, and isolated candidates
    form their own groups. Groups are numbered in the order of the indices of their peaks.
    """
    height = support
    root = np.arange(height.size)
    mode = np.arange(height.size)

    def find(vertex):
        while root[vertex] != vertex:
            root[vertex] = root[root[vertex]]
            vertex = root[vertex]
        return vertex

    adjacency = [np.flatnonzero(row) for row in adjacent]
    edges = [
        (min(height[a], height[b]), float(np.linalg.norm((points[a] - points[b]) / scale)),
         a, int(b))
        for a, neighbors in enumerate(adjacency) for b in neighbors if a < b
    ]
    edges.sort(key=lambda edge: (-edge[0], edge[1], node_ids[edge[2]], node_ids[edge[3]]))
    for level, _, a, b in edges:
        a, b = find(a), find(b)
        if a == b or (height[mode[a]] > level and height[mode[b]] > level):
            continue
        root[b] = a
        if (height[mode[b]] > height[mode[a]]
                or (height[mode[b]] == height[mode[a]]
                    and node_ids[mode[b]] < node_ids[mode[a]])):
            mode[a] = mode[b]
    components = np.flatnonzero(root == np.arange(height.size))
    ordered = components[np.argsort(node_ids[mode[components]])]
    label = {int(component): rank for rank, component in enumerate(ordered)}
    return np.array([label[find(vertex)] for vertex in range(height.size)])


def _effective_number(weights):
    """Return the rounded-up effective number of positive level gains."""
    positive = weights[weights > 0.0]
    if not positive.size:
        return 0
    share = positive / positive.sum()
    return int(np.ceil(np.exp(-np.sum(share * np.log(share)))))


def _integrate_groups(group_of, support, edge_counts, group_count, points, scale):
    """Join the local groups into clusters and return the label of every node.

    Groups and noncandidates are the vertices of a graph whose edges carry the competition
    counts across their boundaries. A maximum spanning forest on these counts gives the
    persistence rho = 1 - h_join / h_low of every split, with h_low the lower peak height and
    h_join the edge count. The Ward gains of the splits are summed per level of persistence and
    weighted by rho. The ceil(exp(entropy)) most persistent levels are cut.
    Nodes in trees with no local group receive the label -1.
    """
    vertex = np.where(group_of >= 0, group_of, group_count + np.cumsum(group_of < 0) - 1)
    total = group_count + int(np.sum(group_of < 0))
    mass = np.zeros(total)
    np.add.at(mass, vertex, support)
    # contract the local groups and sum the competition counts across every boundary
    pairs = np.array(list(edge_counts.keys()), dtype=int).reshape(-1, 2)
    counts = np.array(list(edge_counts.values()), dtype=float)
    rows, cols = vertex[pairs[:, 0]], vertex[pairs[:, 1]]
    keep = rows != cols
    crossing_length = np.linalg.norm(
        (points[pairs[keep, 0]] - points[pairs[keep, 1]]) / scale, axis=1
    )
    rows, cols, counts = rows[keep], cols[keep], counts[keep]
    low, high = np.minimum(rows, cols), np.maximum(rows, cols)
    joined, index = np.unique(low * total + high, return_inverse=True)
    flow = np.bincount(index, weights=counts)
    min_crossing_length = np.full(joined.size, np.inf)
    np.minimum.at(min_crossing_length, index, crossing_length)
    rows, cols = joined // total, joined % total
    # Each cross-group encounter is a win for exactly one endpoint.
    degree = np.bincount(rows, weights=flow, minlength=total)
    degree += np.bincount(cols, weights=flow, minlength=total)
    # height is h_v^2 = max(M_v, E_v) (M_v + E_v) with the support M_v and the external
    # competition count E_v. edge_height is h_join^2.
    height = np.maximum(mass, degree) * (mass + degree)
    edge_height = flow * flow
    order = np.lexsort((cols, rows, min_crossing_length, -edge_height))
    root = np.arange(total)
    forest = []
    birth = np.zeros(len(rows))
    active = np.arange(total) < group_count

    def find(vertex):
        while root[vertex] != vertex:
            root[vertex] = root[root[vertex]]
            vertex = root[vertex]
        return vertex

    # maximum spanning forest on the competition counts (0-dimensional PH)
    for edge in order:
        a, b = find(rows[edge]), find(cols[edge])
        if a == b:
            continue
        forest.append(edge)
        if active[a] and active[b]:
            birth[edge] = min(height[a], height[b])
        height[a] = max(height[a], height[b])
        root[b] = a
        active[a] |= active[b]
    forest = np.asarray(forest, dtype=int)
    # life is (h_low / h_join)^2, which increases with rho. Forest edges that join no two
    # groups have no birth and are contracted first.
    life = birth / edge_height
    edges = forest[birth[forest] > 0]
    edges = edges[np.argsort(life[edges], kind="stable")]
    root[:] = np.arange(total)
    for edge in forest[birth[forest] == 0]:
        root[find(cols[edge])] = find(rows[edge])
    core = np.array([find(i) for i in range(group_count)], dtype=int)
    region = np.array([find(i) for i in vertex], dtype=int)
    weight = np.bincount(region, weights=support, minlength=total)
    # The position of a region is the weighted mean of the candidates in its local group.
    member = group_of >= 0
    moment = np.zeros((total, points.shape[1]))
    np.add.at(moment, region[member], support[member, None] * points[member])
    moment[core] *= (weight[core] / mass[:group_count])[:, None]
    # Ward gains of the splits, merged in increasing persistence and summed per level
    levels, index = np.unique(life[edges], return_inverse=True)
    gains = np.zeros(len(levels))
    for i, edge in zip(index, edges):
        a, b = find(rows[edge]), find(cols[edge])
        delta = (moment[a] / weight[a] - moment[b] / weight[b]) / scale
        gains[i] += _ward(weight[a], weight[b], delta @ delta)
        weight[a] += weight[b]
        moment[a] += moment[b]
        root[b] = a
    # rho = 1 - 1 / sqrt(level)
    contribution = gains * (1 - 1 / np.sqrt(levels))
    count = min(len(levels), _effective_number(contribution))
    cutoff = levels[-count] if count else np.inf
    cut = life >= cutoff
    root[:] = np.arange(total)
    for edge in forest[~cut[forest]]:
        root[find(cols[edge])] = find(rows[edge])
    groups = np.arange(group_count)
    group_roots = np.array([find(group) for group in groups])
    _, label = np.unique(group_roots, return_inverse=True)
    root_cluster = dict(zip(group_roots.tolist(), label.tolist()))
    vertex_cluster = np.array([root_cluster.get(find(v), -1) for v in range(total)])
    return vertex_cluster[vertex]


class SOPPH:
    """Learn nodes one sample at a time and extract clusters by persistent homology."""

    def __init__(self):
        self.nodes_ = None
        self.support_ = None
        self.edge_counts_ = {}
        self.window_size_ = INITIAL_WINDOW
        self.admission_radius_ = np.inf
        self.metric_ = None
        self.n_clusters_ = 0
        self.n_active_nodes_ = 0

        self._buffer = []  # history H, the newest 2 Lambda winner positions
        self._since_calibration = 0  # samples learned since the last recalculation
        self._seen = 0  # number of samples learned so far
        self._winner = -1  # node that took the last sample

        # nodes (views of the first K rows of the storage arrays below)
        self._birth = np.empty(0, dtype=np.int64)  # _seen when the node was created
        self._last_win = np.empty(0, dtype=np.int64)  # _seen when the node last won
        self._last_runner_up = np.empty(0, dtype=np.int64)  # _seen when last runner-up, 0 if never

        # storage arrays with spare rows, grown by doubling
        self._node_capacity = 0
        self._node_storage = None
        self._support_storage = None
        self._birth_storage = None
        self._last_win_storage = None
        self._last_runner_up_storage = None

    # ------------------------------------------------------------------------------------------
    # Learning and prediction
    # ------------------------------------------------------------------------------------------
    def fit(self, samples, y=None):
        """Learn the rows of samples one at a time, in the given order. y is ignored."""
        samples = np.asarray(samples, dtype=np.float64)
        if self.nodes_ is None:
            dimension = samples.shape[1]
            self.nodes_ = np.empty((0, dimension))
            self.support_ = np.empty(0)
            self.metric_ = np.ones(dimension)
        for sample in samples:
            self._learn(sample)
            self._buffer.append(self.nodes_[self._winner].copy())
            del self._buffer[:-2 * self.window_size_]
            self._since_calibration += 1
            if self._since_calibration >= self.window_size_:
                self._calibrate()
        return self

    def predict(self, samples):
        """Cluster label of every row of samples, from its nearest labelled node."""
        samples = np.asarray(samples, dtype=np.float64)
        nodes, labels = self._extract_clusters()
        nodes = nodes / self.metric_
        nearest = np.empty(samples.shape[0], dtype=np.intp)
        workspace = np.empty(
            (min(DISTANCE_BLOCK_ROWS, samples.shape[0]), nodes.shape[0]),
            dtype=np.float64,
        )
        for start in range(0, samples.shape[0], DISTANCE_BLOCK_ROWS):
            block = samples[start:start + DISTANCE_BLOCK_ROWS]
            distances = workspace[:block.shape[0]]
            cdist(block / self.metric_, nodes, "sqeuclidean", out=distances)
            nearest[start:start + block.shape[0]] = np.argmin(distances, axis=1)
        return labels[nearest]

    def fit_predict(self, samples, y=None):
        """fit(samples) followed by predict(samples)."""
        return self.fit(samples).predict(samples)

    @property
    def n_nodes_(self):
        return 0 if self.nodes_ is None else self.nodes_.shape[0]

    # ------------------------------------------------------------------------------------------
    # One sample: winner search, new node or update, removal of dormant nodes
    # ------------------------------------------------------------------------------------------
    def _learn(self, sample):
        """Add a node when the Ward increase exceeds R^2, otherwise update the winner."""
        self._seen += 1
        size = self.n_nodes_
        if size == 0:
            self._add_node(sample)
            self._winner = 0
            return
        distances = _squared_distances(sample[None, :], self.nodes_, self.metric_)[0]
        winner = int(distances.argmin())
        support = self.support_[winner]
        if _ward(support, 1.0, distances[winner]) > self.admission_radius_ ** 2:
            self._add_node(sample)
            self._winner = size
            return
        self._winner = winner
        previous_win = self._last_win[winner]
        self._last_win[winner] = self._seen
        self.support_[winner] += 1
        step = 1.0 / self.support_[winner]
        self.nodes_[winner] += step * (sample - self.nodes_[winner])
        if size < 2:
            return
        distances[winner] = np.inf
        runner_up = int(distances.argmin())
        key = (min(winner, runner_up), max(winner, runner_up))
        self.edge_counts_[key] = self.edge_counts_.get(key, 0) + 1
        self._review(winner, runner_up, previous_win)

    def _add_node(self, sample):
        """Append the sample as a node of support one."""
        size = self.n_nodes_
        if self._node_storage is None or size + 1 > self._node_capacity:
            self._reserve_nodes(size + 1, sample.size)
        self._node_storage[size] = sample
        self._support_storage[size] = 1.0
        self._birth_storage[size] = self._seen
        self._last_win_storage[size] = self._seen
        self._last_runner_up_storage[size] = 0
        self._resize_node_views(size + 1)

    def _review(self, winner, runner_up, previous_win):
        """Delete dormant singletons. If any, absorb dormant one-run nodes and merge pairs."""
        u = self._last_runner_up[winner]
        v = max(self._last_runner_up[runner_up], self._last_win[runner_up])
        self._last_runner_up[runner_up] = self._seen
        if u <= previous_win or v == self._birth[runner_up] or u == v:
            return
        last = np.maximum(self._last_win, self._last_runner_up)
        dormant = (last < min(u, v)) & (self._seen - last > last - self._birth)
        single = dormant & (self.support_ == 1.0)
        if not single.any():
            return
        self._winner -= int(np.count_nonzero(single[:self._winner]))
        self._forget(~single)
        dormant = dormant[~single]
        candidate = self._candidate_mask()
        if candidate is None:
            return
        one_run = dormant & ~candidate & (self.support_ == self._last_win - self._birth + 1)
        if one_run.any():
            source = np.flatnonzero(one_run)
            recipients = np.flatnonzero(candidate)
            choice, _ = self._ward_choice(source, recipients)
            self._join(source, recipients[choice])
            dormant = dormant[~one_run]
        if np.count_nonzero(dormant) >= 2:
            self._merge_dormant_pairs(dormant)

    def _merge_dormant_pairs(self, dormant):
        """Merge dormant pairs that are each other's Ward-cheapest partner among all nodes."""
        rest = np.flatnonzero(dormant)
        # Each unordered pair has one Ward cost. Mirror distances for row minima.
        weight = self.support_[rest]
        ward = squareform(pdist(self.nodes_[rest], "sqeuclidean", w=1.0 / self.metric_**2))
        ward = _ward(weight[:, None], weight, ward)
        np.fill_diagonal(ward, np.inf)
        partner = ward.argmin(axis=1)
        cost = ward[np.arange(rest.size), partner]
        del ward
        order = np.arange(rest.size)
        mutual = (order < partner) & (partner[partner] == order)
        keep, drop = order[mutual], partner[mutual]
        others = np.flatnonzero(~dormant)
        if others.size:
            for end in range(2):
                own, partner = (keep, drop) if end == 0 else (drop, keep)
                rival, rival_cost = self._ward_choice(rest[own], others)
                first = (cost[own] < rival_cost) | (
                    (cost[own] == rival_cost) & (rest[partner] < others[rival]))
                keep, drop = keep[first], drop[first]
        if keep.size:
            self._join(rest[drop], rest[keep])

    def _ward_choice(self, rows, columns):
        """Ward-cheapest column of every row except itself, and its cost; lowest index on ties."""
        points, support = self.nodes_, self.support_
        choice = np.empty(rows.size, dtype=np.intp)
        cost = np.empty(rows.size)
        for start in range(0, rows.size, DISTANCE_BLOCK_ROWS):
            block = rows[start:start + DISTANCE_BLOCK_ROWS]
            ward = _squared_distances(points[block], points[columns], self.metric_)
            n_block, n_columns = support[block, None], support[columns]
            ward = _ward(n_block, n_columns, ward)
            ward[block[:, None] == columns] = np.inf
            best = ward.argmin(axis=1)
            choice[start:start + block.size] = best
            cost[start:start + block.size] = ward[np.arange(block.size), best]
        return choice, cost

    def _join(self, source, target):
        """Absorb the sources into the targets and keep the index of the winner."""
        self._winner -= int(np.count_nonzero(source < self._winner))
        self._absorb_nodes(source, target)

    # ------------------------------------------------------------------------------------------
    # Recalculation every Lambda samples
    # ------------------------------------------------------------------------------------------
    def _calibrate(self):
        """Recalculate Lambda, the feature scales and R, then merge candidate pairs."""
        self._since_calibration = 0
        current = self.window_size_
        scale = _feature_metric(self.nodes_)
        recent = np.vstack(self._buffer[-2 * current:])[::-1]
        distances = squareform(pdist(recent, w=1.0 / scale**2))
        size = _window_length(distances, self.admission_radius_)
        if size < 2 or (size == distances.shape[0] and size <= current):
            return
        self.window_size_ = size
        self.admission_radius_ = _mean_tree_edge(distances[:size, :size])
        self.metric_ = scale
        self._merge_candidates()

    def _candidate_mask(self):
        """True for the nodes whose support reaches the upper median of supports above one."""
        support = self.support_
        mature = support[support > 1.0]
        if mature.size == 0:
            return None
        middle = mature.size // 2
        mature.partition(middle)
        return support >= mature[middle]

    def _merge_candidates(self):
        """Merge reciprocal Ward-cheapest candidate pairs that share an edge, at cost <= R^2."""
        if not self.edge_counts_:
            return
        candidate = self._candidate_mask()
        if candidate is None:
            return
        pairs = np.fromiter(chain.from_iterable(self.edge_counts_), dtype=int,
                            count=2 * len(self.edge_counts_)).reshape(-1, 2)
        left, right = pairs.T
        among = candidate[left] & candidate[right]
        left, right = left[among], right[among]
        if left.size == 0:
            return
        delta = (self.nodes_[left] - self.nodes_[right]) / self.metric_
        n_left, n_right = self.support_[left], self.support_[right]
        cost = _ward(n_left, n_right, np.sum(delta * delta, axis=1))
        eligible = cost <= self.admission_radius_ ** 2
        if not eligible.any():
            return
        left, right, cost = left[eligible], right[eligible], cost[eligible]
        source = np.concatenate([left, right])
        target = np.concatenate([right, left])
        directed_cost = np.concatenate([cost, cost])
        size = self.n_nodes_
        best = np.full(size, np.inf)
        np.minimum.at(best, source, directed_cost)
        cheapest = directed_cost == best[source]
        # among equally cheap partners, the lowest index is taken
        partner = np.full(size, size)
        np.minimum.at(partner, source[cheapest], target[cheapest])
        partner[partner == size] = -1
        low = np.flatnonzero(partner >= 0)
        high = partner[low]
        mutual = (high > low) & (partner[high] == low)
        low, high = low[mutual], high[mutual]
        if low.size:
            self._absorb_nodes(high, low)

    def _absorb_nodes(self, source, target):
        """Merge the sources into the targets: support-weighted mean, summed support and edges.

        A merged node keeps the earliest birth and the latest win and runner-up times.
        """
        np.minimum.at(self._birth, target, self._birth[source])
        np.maximum.at(self._last_win, target, self._last_win[source])
        np.maximum.at(self._last_runner_up, target, self._last_runner_up[source])
        gone = self.support_[source]
        mass = self.support_.copy()
        moment = np.zeros_like(self.nodes_)
        np.add.at(mass, target, gone)
        np.add.at(moment, target, gone[:, None] * self.nodes_[source])
        touched = np.unique(target)
        self.nodes_[touched] = (
            self.support_[touched, None] * self.nodes_[touched] + moment[touched]
        ) / mass[touched, None]
        self.support_[:] = mass
        keep = np.ones(self.n_nodes_, dtype=bool)
        keep[source] = False
        representative = np.arange(self.n_nodes_)
        representative[source] = target
        mapping = (np.cumsum(keep) - 1)[representative]
        edges = {}
        for (a, b), count in self.edge_counts_.items():
            a, b = int(mapping[a]), int(mapping[b])
            if a != b:
                key = (min(a, b), max(a, b))
                edges[key] = edges.get(key, 0) + count
        self.edge_counts_ = edges
        self._retain_nodes(keep)

    def _forget(self, keep):
        """Delete the nodes not in keep together with their edges."""
        index = (np.cumsum(keep) - 1).tolist()
        alive = keep.tolist()
        self.edge_counts_ = {
            (index[i], index[j]): count
            for (i, j), count in self.edge_counts_.items() if alive[i] and alive[j]
        }
        self._retain_nodes(keep)

    # ------------------------------------------------------------------------------------------
    # Cluster extraction
    # ------------------------------------------------------------------------------------------
    def _extract_clusters(self):
        """Labelled nodes and their cluster labels."""
        if self.n_nodes_ == 0:
            raise ValueError("Call fit with at least one sample before calling predict.")
        candidate = self._candidate_mask()
        if candidate is None:
            raise ValueError(
                "Cluster extraction requires a node with support greater than one."
            )
        candidates = np.flatnonzero(candidate)
        points = self.nodes_[candidates]
        graph = self._candidate_graph(points, candidates)
        support = self.support_
        groups = _local_ph_groups(points, support[candidates], candidates, graph, self.metric_)
        group_of = np.full(self.n_nodes_, -1, dtype=int)
        group_of[candidates] = groups
        labels = _integrate_groups(group_of, support, self.edge_counts_, int(groups.max()) + 1,
                                   self.nodes_, self.metric_)
        active = np.flatnonzero(labels >= 0)
        self.n_clusters_ = int(labels.max()) + 1
        self.n_active_nodes_ = int(active.size)
        return self.nodes_[active], labels[active]

    def _candidate_graph(self, points, candidates):
        """Reciprocal nearest neighbours among the candidates that share a competition edge."""
        geometric = _mutual_knn(points, self.metric_)
        position = {int(node): index for index, node in enumerate(candidates)}
        learned = np.zeros_like(geometric)
        for left, right in self.edge_counts_:
            i, j = position.get(left), position.get(right)
            if i is not None and j is not None:
                learned[i, j] = True
                learned[j, i] = True
        return geometric & learned

    # ------------------------------------------------------------------------------------------
    # Node storage
    # ------------------------------------------------------------------------------------------
    _FIELDS = (
        ("nodes_", "_node_storage", True, np.float64),
        ("support_", "_support_storage", False, np.float64),
        ("_birth", "_birth_storage", False, np.int64),
        ("_last_win", "_last_win_storage", False, np.int64),
        ("_last_runner_up", "_last_runner_up_storage", False, np.int64),
    )

    def _reserve_nodes(self, required, dimension):
        """Grow the storage arrays to at least `required` rows, keeping the occupied rows."""
        size = self.n_nodes_
        if required <= self._node_capacity and all(
            getattr(self, storage) is not None
            and getattr(self, name).base is getattr(self, storage)
            and getattr(self, name).shape == ((size, dimension) if wide else (size,))
            and getattr(self, name).strides == getattr(self, storage).strides
            and getattr(self, name).ctypes.data == getattr(self, storage).ctypes.data
            for name, storage, wide, _ in self._FIELDS
        ):
            return
        capacity = self._node_capacity
        if required > capacity or capacity == 0:
            capacity = max(16, 2 * capacity, required)
        for name, storage, wide, dtype in self._FIELDS:
            values = np.empty((capacity, dimension) if wide else (capacity,), dtype=dtype)
            if size:
                values[:size] = getattr(self, name)
            setattr(self, storage, values)
        self._node_capacity = capacity
        self._resize_node_views(size)

    def _resize_node_views(self, size):
        """Point the node attributes at the first `size` rows of the storage arrays."""
        for name, storage, _, _ in self._FIELDS:
            setattr(self, name, getattr(self, storage)[:size])

    def _retain_nodes(self, keep):
        """Move the rows in keep to the front, in their order, and shrink the views."""
        self._reserve_nodes(self.n_nodes_, self.nodes_.shape[1])
        size = int(np.count_nonzero(keep))
        for name, storage, _, _ in self._FIELDS:
            getattr(self, storage)[:size] = getattr(self, name)[keep]
        self._resize_node_views(size)

    _WORKSPACES = ("_node_storage", "_support_storage", "_birth_storage",
                   "_last_win_storage", "_last_runner_up_storage")

    def __getstate__(self):
        """Pickle the model without the storage arrays and workspaces."""
        state = self.__dict__.copy()
        state.pop("_node_capacity", None)
        for name in self._WORKSPACES:
            state.pop(name, None)
        return state

    def __setstate__(self, state):
        """Restore a pickled model and rebuild its storage arrays."""
        self.__dict__.update(state)
        self._node_capacity = 0
        for name in self._WORKSPACES:
            setattr(self, name, None)
        if self.nodes_ is not None:
            self._reserve_nodes(self.n_nodes_, self.nodes_.shape[1])
