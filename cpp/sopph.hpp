// Copyright (c) 2025-2026 Naoki Masuyama
// SPDX-License-Identifier: MIT

// SOPPH: Self-Organizing Prototypes with cluster extraction via Persistent Homology.
//
//     SOPPH model;                                 // a new model, with no hyperparameter to set
//     model.fit(X);                                // learn the rows of X one at a time, in order
//     std::vector<int> labels = model.predict(Y);  // cluster label of every row of Y
//
// X and Y are std::vector<std::vector<double>>, one inner vector per sample.
// fit can be called again with new samples. The model keeps learning from where it stopped, so a
// data stream can be given chunk by chunk. fit_predict(X) is fit(X) followed by predict(X).
//
// How it works (one sample x at a time, in the notation of the paper)
//   Distance      d(x, y)^2 = sum_f (x_f - y_f)^2 / a_f^(2 gamma), where a_f is the mean absolute
//                 deviation of the nodes from their median in feature f and
//                 gamma = max(1 - CV^-2, 0) with the coefficient of variation CV of {a_f}.
//   Merge cost    Merging nodes i and j with supports M_i and M_j costs
//                   Delta_Ward(i, j) = M_i M_j / (M_i + M_j) d(y_i, y_j)^2.
//   Node learning s1 and s2 are the nearest and second-nearest nodes. x is a node of support one.
//                   Delta_Ward(x, s1) <= R^2 : y_s1 moves to the mean of its samples, M_s1 and
//                                              the competition count E_comp(s1, s2) grow by one,
//                                              and the removal below is checked.
//                   Delta_Ward(x, s1) >  R^2 : x becomes a new node.
//                 The position of the updated or new node joins the history H of the latest
//                 2 Lambda positions. The samples are not stored.
//   Removal       A node takes part in a sample as s1 or s2. t_birth, t_win, and t_active are the
//                 times of its creation, last win (as s1), and last participation. The removal
//                 runs when, before the update, t_active > t_win for s1, t_active > t_birth for
//                 s2, and the two t_active differ. t_ref is the smaller of the two.
//                   Dormant      nodes with t_active < t_ref and
//                                t - t_active > t_active - t_birth at the current time t.
//                   Deletion     dormant nodes of support one are deleted. The steps below run
//                                only when a node is deleted.
//                   Absorption   dormant noncandidate nodes with M = t_win - t_birth + 1 join the
//                                candidate node with the smallest merge cost.
//                   Merging      the remaining dormant nodes merge in pairs that select each
//                                other by the smallest merge cost among all nodes.
//                 Candidate nodes are the nodes whose support is at least the upper median of
//                 the supports greater than one.
//   Recalculation Every Lambda samples, from the nodes and H:
//                   Lambda       the positions are taken from the newest up to the first repeated
//                                one. The overlap of position i is
//                                o_i = max(0, 1 - d_near_i / mean(d_near)), where d_near_i is the
//                                distance to the nearest newer position, and o_1 = 1. Lambda is
//                                the largest number of positions before the sum of o_i o_j over
//                                their pairs reaches the number of positions, or all of them when
//                                the sum does not reach it or R is infinite.
//                   R            the mean edge length of the minimum spanning tree of these
//                                Lambda positions.
//                   Merging      two candidate nodes with E_comp > 0 and Delta_Ward <= R^2 merge
//                                when the merge cost is the smallest for both.
//                 The previous values remain when the new Lambda is below two, or when it is the
//                 whole history and does not exceed the current Lambda.
//   Extraction    1. Local groups: candidate nodes that are mutual k nearest neighbors with
//                    E_comp > 0 are linked, k = ceil(sqrt(log(number of candidate nodes))). The
//                    links are added in descending order of support, and each resulting group
//                    has one peak of support.
//                 2. Persistence: each local group and each noncandidate node is a vertex of
//                    support M_v and external competition count E_v, with the height
//                    h_v = sqrt(max(M_v, E_v) (M_v + E_v)). The vertices are joined into a
//                    maximum spanning forest on the competition counts. An edge of count h_join
//                    between two components with local groups has the persistence
//                    rho = 1 - h_join / h_low, where h_low is the lower peak height of the two.
//                 3. Cut: the merge costs at each level of persistence are summed and multiplied
//                    by rho. The N_level = ceil(exp(entropy of their shares)) most persistent
//                    levels are cut. The components with a local group are the clusters.
//   Prediction    A sample gets the label of its nearest labeled node.
//
// Accessors (read only)
//   nodes()             [K x d] y_k, positions of the nodes in the original feature space
//   support()           [K] M_k, number of samples represented by every node
//   edge_counts()       map {(i, j): count}, i < j, E_comp, competition counts of the nodes
//   n_nodes()           K, the number of nodes
//   window_size()       Lambda, current recalculation interval
//   admission_radius()  R, the square root of the threshold on the merge cost
//   metric()            [d] a_f^gamma, current feature scales of the distance
//   n_active_nodes()    number of nodes with a cluster label, set by predict
//   n_clusters()        C, the number of clusters, set by predict
//
// Network size (the three counts printed by the main programs)
//   all nodes      n_nodes()
//   active nodes   n_active_nodes() after predict
//   clusters       n_clusters() after predict
//
// predict returns cluster labels that start at 0.
//
// The constants and rules are the values used in the paper.
//
// Requires a C++17 compiler and no other library.

#ifndef SOPPH_HPP
#define SOPPH_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

class SOPPH {
public:
    using Matrix = std::vector<std::vector<double>>;
    using EdgeMap = std::map<std::pair<int, int>, long long>;

    // initial Lambda
    static constexpr std::size_t INITIAL_WINDOW = 2;

    // ---------------------------------------------------------------------------------------------
    // Learning and prediction
    // ---------------------------------------------------------------------------------------------

    // Learn the rows of X one at a time, in the given order.
    SOPPH& fit(const Matrix& X) {
        for (const std::vector<double>& x : X) {
            if (metric_.empty()) {
                dimension_ = x.size();
                metric_.assign(dimension_, 1.0);
                weights_.assign(dimension_, 1.0);
            } else if (x.size() != dimension_) {
                throw std::invalid_argument("SOPPH: all samples must have the same length");
            }
            learn(x);
            buffer_.push_back(nodes_[winner_]);
            while (buffer_.size() > 2 * window_size_) {
                buffer_.pop_front();
            }
            since_calibration_ += 1;
            if (since_calibration_ >= window_size_) {
                calibrate();
            }
        }
        return *this;
    }

    // Cluster label of every row of X, from its nearest labelled node.
    std::vector<int> predict(const Matrix& X) {
        std::vector<int> labels = extract_clusters();
        std::vector<int> active;
        for (std::size_t k = 0; k < labels.size(); ++k) {
            if (labels[k] >= 0) {
                active.push_back(static_cast<int>(k));
            }
        }
        std::vector<int> result(X.size());
        for (std::size_t n = 0; n < X.size(); ++n) {
            double best = std::numeric_limits<double>::infinity();
            int nearest = active[0];
            for (int k : active) {
                double distance = 0.0;
                for (std::size_t f = 0; f < dimension_; ++f) {
                    const double q = X[n][f] / metric_[f] - nodes_[k][f] / metric_[f];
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

    // fit(X) followed by predict(X).
    std::vector<int> fit_predict(const Matrix& X) {
        fit(X);
        return predict(X);
    }

    const Matrix& nodes() const { return nodes_; }
    const std::vector<double>& support() const { return support_; }
    const EdgeMap& edge_counts() const { return edges_; }
    std::size_t n_nodes() const { return nodes_.size(); }
    std::size_t window_size() const { return window_size_; }
    double admission_radius() const { return admission_radius_; }
    const std::vector<double>& metric() const { return metric_; }
    int n_active_nodes() const { return n_active_nodes_; }
    int n_clusters() const { return n_clusters_; }

private:
    static constexpr double INF = std::numeric_limits<double>::infinity();

    std::size_t dimension_ = 0;
    Matrix nodes_;
    std::vector<double> support_;
    std::vector<long long> birth_;           // seen_ when the node was created
    std::vector<long long> last_win_;        // seen_ when the node last won
    std::vector<long long> last_runner_up_;  // seen_ when last runner-up, 0 if never
    EdgeMap edges_;
    std::size_t window_size_ = INITIAL_WINDOW;
    double admission_radius_ = INF;
    std::vector<double> metric_;
    std::vector<double> weights_;  // 1 / s^2
    std::deque<std::vector<double>> buffer_;  // history H, the newest 2 Lambda winner positions
    std::size_t since_calibration_ = 0;       // samples learned since the last recalculation
    long long seen_ = 0;                      // number of samples learned so far
    int winner_ = -1;                         // node that took the last sample
    int n_active_nodes_ = 0;
    int n_clusters_ = 0;

    // ---------------------------------------------------------------------------------------------
    // Metric, window and admission radius
    // ---------------------------------------------------------------------------------------------

    // Squared distance between a and b with feature weights w = 1 / s^2.
    static double weighted_squared_distance(const std::vector<double>& a,
                                            const std::vector<double>& b,
                                            const std::vector<double>& weights) {
        double total = 0.0;
        for (std::size_t f = 0; f < a.size(); ++f) {
            const double d = a[f] - b[f];
            total += weights[f] * d * d;
        }
        return total;
    }

    // Feature weights 1 / s^2 of the scales s.
    static std::vector<double> inverse_squares(const std::vector<double>& scale) {
        std::vector<double> weights(scale.size());
        for (std::size_t f = 0; f < scale.size(); ++f) {
            weights[f] = 1.0 / (scale[f] * scale[f]);
        }
        return weights;
    }

    // Squared distance between a and b, each feature divided by its scale.
    static double squared_distance(const std::vector<double>& a, const std::vector<double>& b,
                                   const std::vector<double>& scale) {
        double total = 0.0;
        for (std::size_t f = 0; f < a.size(); ++f) {
            const double q = (a[f] - b[f]) / scale[f];
            total += q * q;
        }
        return total;
    }

    // Ward cost of merging supports n and m at the given squared distance.
    static double ward(double n, double m, double squared) { return n * m / (n + m) * squared; }

    // Adaptively powered mean absolute deviations of the points from their median.
    static std::vector<double> feature_metric(const Matrix& points) {
        const std::size_t count = points.size();
        const std::size_t dimension = points[0].size();
        std::vector<double> robust(dimension);
        std::vector<double> column(count);
        for (std::size_t f = 0; f < dimension; ++f) {
            for (std::size_t n = 0; n < count; ++n) {
                column[n] = points[n][f];
            }
            std::sort(column.begin(), column.end());
            const double median = count % 2 ? column[count / 2]
                                            : 0.5 * (column[count / 2 - 1] + column[count / 2]);
            double deviation = 0.0;
            for (std::size_t n = 0; n < count; ++n) {
                deviation += std::abs(points[n][f] - median);
            }
            deviation /= static_cast<double>(count);
            robust[f] = deviation > 0.0 ? deviation : 1.0;
        }
        const double mean = std::accumulate(robust.begin(), robust.end(), 0.0) / dimension;
        double variance = 0.0;
        for (double r : robust) {
            variance += (r - mean) * (r - mean);
        }
        variance /= static_cast<double>(dimension);
        const double cv2 = variance / (mean * mean);
        const double gamma = cv2 > 0.0 ? std::max(1.0 - 1.0 / cv2, 0.0) : 0.0;
        for (double& r : robust) {
            r = std::pow(r, gamma);
        }
        return robust;
    }

    // Window length over newest-first positions with the given distance matrix.
    // The positions before the first repeated position are used. With a finite positive radius,
    // the window ends just before the sum of o_i o_j over its pairs reaches its length.
    static std::size_t window_length(const Matrix& distances, double radius) {
        std::size_t size = distances.size();
        for (std::size_t i = 1; i < size; ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                if (distances[i][j] == 0.0) {
                    size = i;
                    break;
                }
            }
        }
        if (size < 2 || !(radius > 0.0 && radius < INF)) {
            return size;
        }
        std::vector<double> gaps(size, INF);
        double mean = 0.0;
        for (std::size_t i = 1; i < size; ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                gaps[i] = std::min(gaps[i], distances[i][j]);
            }
            mean += gaps[i];
        }
        mean /= static_cast<double>(size - 1);
        double prefix = 1.0;  // o_1 + ... + o_m
        double pairs = 0.0;   // sum of o_i o_j over the pairs of the first m + 1 positions
        for (std::size_t m = 1; m < size; ++m) {
            const double overlap = std::max(1.0 - gaps[m] / mean, 0.0);
            pairs += overlap * prefix;
            prefix += overlap;
            if (pairs >= static_cast<double>(m + 1)) {
                return m;
            }
        }
        return size;
    }

    // Mean edge length of the minimum spanning tree (Prim) of the first size points, the mean
    // death time of 0-dim PH.
    static double mean_tree_edge(const Matrix& distances, std::size_t size) {
        std::vector<double> nearest(distances[0].begin(), distances[0].begin() + size);
        std::vector<bool> reached(size, false);
        reached[0] = true;
        double total = 0.0;
        for (std::size_t step = 0; step + 1 < size; ++step) {
            std::size_t point = size;
            for (std::size_t i = 0; i < size; ++i) {
                if (!reached[i] && (point == size || nearest[i] < nearest[point])) {
                    point = i;
                }
            }
            total += nearest[point];
            reached[point] = true;
            for (std::size_t i = 0; i < size; ++i) {
                nearest[i] = std::min(nearest[i], distances[point][i]);
            }
        }
        return total / static_cast<double>(size - 1);
    }

    // ---------------------------------------------------------------------------------------------
    // One sample: winner search, new node or update, removal of dormant nodes
    // ---------------------------------------------------------------------------------------------

    // Add a node when the Ward increase exceeds R^2, otherwise update the winner.
    void learn(const std::vector<double>& sample) {
        seen_ += 1;
        const int size = static_cast<int>(nodes_.size());
        if (size == 0) {
            add_node(sample);
            winner_ = 0;
            return;
        }
        std::vector<double> distances(size);
        int winner = 0;
        for (int k = 0; k < size; ++k) {
            distances[k] = weighted_squared_distance(sample, nodes_[k], weights_);
            if (distances[k] < distances[winner]) {
                winner = k;
            }
        }
        if (ward(support_[winner], 1.0, distances[winner]) >
            admission_radius_ * admission_radius_) {
            add_node(sample);
            winner_ = size;
            return;
        }
        winner_ = winner;
        const long long previous_win = last_win_[winner];
        last_win_[winner] = seen_;
        support_[winner] += 1.0;
        const double step = 1.0 / support_[winner];
        for (std::size_t f = 0; f < dimension_; ++f) {
            nodes_[winner][f] += step * (sample[f] - nodes_[winner][f]);
        }
        if (size < 2) {
            return;
        }
        distances[winner] = INF;
        int runner_up = 0;
        for (int k = 1; k < size; ++k) {
            if (distances[k] < distances[runner_up]) {
                runner_up = k;
            }
        }
        edges_[{std::min(winner, runner_up), std::max(winner, runner_up)}] += 1;
        review(winner, runner_up, previous_win);
    }

    // Append the sample as a node of support one.
    void add_node(const std::vector<double>& sample) {
        nodes_.push_back(sample);
        support_.push_back(1.0);
        birth_.push_back(seen_);
        last_win_.push_back(seen_);
        last_runner_up_.push_back(0);
    }

    // Delete dormant singletons. If any, absorb dormant one-run nodes and merge pairs.
    void review(int winner, int runner_up, long long previous_win) {
        const long long u = last_runner_up_[winner];
        const long long v = std::max(last_runner_up_[runner_up], last_win_[runner_up]);
        last_runner_up_[runner_up] = seen_;
        if (u <= previous_win || v == birth_[runner_up] || u == v) {
            return;
        }
        const long long first = std::min(u, v);
        std::size_t size = nodes_.size();
        std::vector<bool> dormant(size), keep(size);
        bool any_single = false;
        int before_winner = 0;
        for (std::size_t k = 0; k < size; ++k) {
            const long long last = std::max(last_win_[k], last_runner_up_[k]);
            dormant[k] = last < first && seen_ - last > last - birth_[k];
            const bool single = dormant[k] && support_[k] == 1.0;
            keep[k] = !single;
            any_single = any_single || single;
            before_winner += single && static_cast<int>(k) < winner_ ? 1 : 0;
        }
        if (!any_single) {
            return;
        }
        winner_ -= before_winner;
        forget(keep);
        dormant = select(dormant, keep);
        std::vector<bool> candidate;
        if (!candidate_mask(candidate)) {
            return;
        }
        size = nodes_.size();
        std::vector<int> source, recipients;
        std::vector<bool> one_run(size, false);
        for (std::size_t k = 0; k < size; ++k) {
            one_run[k] = dormant[k] && !candidate[k] &&
                         support_[k] == static_cast<double>(last_win_[k] - birth_[k] + 1);
            if (one_run[k]) {
                source.push_back(static_cast<int>(k));
            }
            if (candidate[k]) {
                recipients.push_back(static_cast<int>(k));
            }
        }
        if (!source.empty()) {
            std::vector<int> choice;
            std::vector<double> cost;
            ward_choice(source, recipients, choice, cost);
            std::vector<int> target(source.size());
            for (std::size_t i = 0; i < source.size(); ++i) {
                target[i] = recipients[choice[i]];
            }
            join(source, target);
            std::vector<bool> retained(size);
            for (std::size_t k = 0; k < size; ++k) {
                retained[k] = !one_run[k];
            }
            dormant = select(dormant, retained);
        }
        if (std::count(dormant.begin(), dormant.end(), true) >= 2) {
            merge_dormant_pairs(dormant);
        }
    }

    // Merge dormant pairs that are each other's Ward-cheapest partner among all nodes.
    void merge_dormant_pairs(const std::vector<bool>& dormant) {
        std::vector<int> rest, others;
        for (std::size_t k = 0; k < dormant.size(); ++k) {
            (dormant[k] ? rest : others).push_back(static_cast<int>(k));
        }
        const std::size_t count = rest.size();
        Matrix cost_matrix(count, std::vector<double>(count, INF));
        for (std::size_t i = 0; i < count; ++i) {
            for (std::size_t j = i + 1; j < count; ++j) {
                const double squared = weighted_squared_distance(
                    nodes_[rest[i]], nodes_[rest[j]], weights_);
                const double cost = ward(support_[rest[i]], support_[rest[j]], squared);
                cost_matrix[i][j] = cost_matrix[j][i] = cost;
            }
        }
        std::vector<int> partner(count);
        std::vector<double> cost(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& row = cost_matrix[i];
            partner[i] = static_cast<int>(std::min_element(row.begin(), row.end()) - row.begin());
            cost[i] = row[partner[i]];
        }
        std::vector<int> keep, drop;
        for (std::size_t i = 0; i < count; ++i) {
            if (static_cast<int>(i) < partner[i] && partner[partner[i]] == static_cast<int>(i)) {
                keep.push_back(static_cast<int>(i));
                drop.push_back(partner[i]);
            }
        }
        if (!others.empty()) {
            for (int end = 0; end < 2; ++end) {
                const std::vector<int>& own = end == 0 ? keep : drop;
                const std::vector<int>& mate = end == 0 ? drop : keep;
                std::vector<int> rows(own.size());
                for (std::size_t i = 0; i < own.size(); ++i) {
                    rows[i] = rest[own[i]];
                }
                std::vector<int> rival;
                std::vector<double> rival_cost;
                ward_choice(rows, others, rival, rival_cost);
                std::vector<int> new_keep, new_drop;
                for (std::size_t i = 0; i < own.size(); ++i) {
                    const double own_cost = cost[own[i]];
                    if (own_cost < rival_cost[i] ||
                        (own_cost == rival_cost[i] && rest[mate[i]] < others[rival[i]])) {
                        new_keep.push_back(keep[i]);
                        new_drop.push_back(drop[i]);
                    }
                }
                keep.swap(new_keep);
                drop.swap(new_drop);
            }
        }
        if (!keep.empty()) {
            std::vector<int> source(drop.size()), target(keep.size());
            for (std::size_t i = 0; i < keep.size(); ++i) {
                source[i] = rest[drop[i]];
                target[i] = rest[keep[i]];
            }
            join(source, target);
        }
    }

    // Ward-cheapest column of every row except itself, and its cost; lowest index on ties.
    void ward_choice(const std::vector<int>& rows, const std::vector<int>& columns,
                     std::vector<int>& choice, std::vector<double>& cost) const {
        choice.assign(rows.size(), 0);
        cost.assign(rows.size(), INF);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const int row = rows[i];
            for (std::size_t j = 0; j < columns.size(); ++j) {
                const int column = columns[j];
                const double value =
                    row == column
                        ? INF
                        : ward(support_[row], support_[column],
                               weighted_squared_distance(nodes_[row], nodes_[column],
                                                         weights_));
                if (j == 0 || value < cost[i]) {
                    choice[i] = static_cast<int>(j);
                    cost[i] = value;
                }
            }
        }
    }

    // Absorb the sources into the targets and keep the index of the winner.
    void join(const std::vector<int>& source, const std::vector<int>& target) {
        const int winner = winner_;
        winner_ -= static_cast<int>(
            std::count_if(source.begin(), source.end(), [winner](int s) { return s < winner; }));
        absorb_nodes(source, target);
    }

    // ---------------------------------------------------------------------------------------------
    // Recalculation every Lambda samples
    // ---------------------------------------------------------------------------------------------

    // Recalculate Lambda, the feature scales and R, then merge candidate pairs.
    void calibrate() {
        since_calibration_ = 0;
        const std::size_t current = window_size_;
        const std::vector<double> scale = feature_metric(nodes_);
        const std::vector<double> weights = inverse_squares(scale);
        const std::size_t count = std::min(buffer_.size(), 2 * current);
        Matrix distances(count, std::vector<double>(count, 0.0));
        for (std::size_t i = 0; i < count; ++i) {
            const std::vector<double>& a = buffer_[buffer_.size() - 1 - i];
            for (std::size_t j = 0; j < i; ++j) {
                const std::vector<double>& b = buffer_[buffer_.size() - 1 - j];
                distances[i][j] = distances[j][i] =
                    std::sqrt(weighted_squared_distance(a, b, weights));
            }
        }
        const std::size_t size = window_length(distances, admission_radius_);
        if (size < 2 || (size == count && size <= current)) {
            return;
        }
        window_size_ = size;
        admission_radius_ = mean_tree_edge(distances, size);
        metric_ = scale;
        weights_ = weights;
        merge_candidates();
    }

    // True for the nodes whose support reaches the upper median of supports above one.
    // Returns false when no support is above one.
    bool candidate_mask(std::vector<bool>& candidate) const {
        std::vector<double> mature;
        for (double s : support_) {
            if (s > 1.0) {
                mature.push_back(s);
            }
        }
        if (mature.empty()) {
            return false;
        }
        const std::size_t middle = mature.size() / 2;
        std::nth_element(mature.begin(), mature.begin() + middle, mature.end());
        candidate.resize(support_.size());
        for (std::size_t k = 0; k < support_.size(); ++k) {
            candidate[k] = support_[k] >= mature[middle];
        }
        return true;
    }

    // Merge reciprocal Ward-cheapest candidate pairs that share an edge, at cost <= R^2.
    void merge_candidates() {
        if (edges_.empty()) {
            return;
        }
        std::vector<bool> candidate;
        if (!candidate_mask(candidate)) {
            return;
        }
        const int size = static_cast<int>(nodes_.size());
        const double limit = admission_radius_ * admission_radius_;
        std::vector<int> left, right;
        std::vector<double> costs;
        for (const auto& edge : edges_) {
            const int a = edge.first.first, b = edge.first.second;
            if (!candidate[a] || !candidate[b]) {
                continue;
            }
            const double cost = ward(support_[a], support_[b],
                                     squared_distance(nodes_[a], nodes_[b], metric_));
            if (cost <= limit) {
                left.push_back(a);
                right.push_back(b);
                costs.push_back(cost);
            }
        }
        if (left.empty()) {
            return;
        }
        std::vector<double> best(size, INF);
        for (std::size_t e = 0; e < left.size(); ++e) {
            best[left[e]] = std::min(best[left[e]], costs[e]);
            best[right[e]] = std::min(best[right[e]], costs[e]);
        }
        // among equally cheap partners, the lowest index is taken
        std::vector<int> partner(size, size);
        for (std::size_t e = 0; e < left.size(); ++e) {
            if (costs[e] == best[left[e]]) {
                partner[left[e]] = std::min(partner[left[e]], right[e]);
            }
            if (costs[e] == best[right[e]]) {
                partner[right[e]] = std::min(partner[right[e]], left[e]);
            }
        }
        std::vector<int> source, target;
        for (int low = 0; low < size; ++low) {
            const int high = partner[low];
            if (high < size && high > low && partner[high] == low) {
                source.push_back(high);
                target.push_back(low);
            }
        }
        if (!source.empty()) {
            absorb_nodes(source, target);
        }
    }

    // Merge the sources into the targets: support-weighted mean, summed support and edges.
    // A merged node keeps the earliest birth and the latest win and runner-up times.
    void absorb_nodes(const std::vector<int>& source, const std::vector<int>& target) {
        const std::size_t size = nodes_.size();
        std::vector<double> mass(support_);
        Matrix moment(size);
        for (std::size_t i = 0; i < source.size(); ++i) {
            const int s = source[i], t = target[i];
            birth_[t] = std::min(birth_[t], birth_[s]);
            last_win_[t] = std::max(last_win_[t], last_win_[s]);
            last_runner_up_[t] = std::max(last_runner_up_[t], last_runner_up_[s]);
            mass[t] += support_[s];
            if (moment[t].empty()) {
                moment[t].assign(dimension_, 0.0);
            }
            for (std::size_t f = 0; f < dimension_; ++f) {
                moment[t][f] += support_[s] * nodes_[s][f];
            }
        }
        for (std::size_t t = 0; t < size; ++t) {
            if (!moment[t].empty()) {
                for (std::size_t f = 0; f < dimension_; ++f) {
                    nodes_[t][f] =
                        (support_[t] * nodes_[t][f] + moment[t][f]) / mass[t];
                }
            }
        }
        support_ = mass;
        std::vector<bool> keep(size, true);
        std::vector<int> representative(size);
        std::iota(representative.begin(), representative.end(), 0);
        for (std::size_t i = 0; i < source.size(); ++i) {
            keep[source[i]] = false;
            representative[source[i]] = target[i];
        }
        const std::vector<int> index = new_indices(keep);
        EdgeMap edges;
        for (const auto& edge : edges_) {
            const int a = index[representative[edge.first.first]];
            const int b = index[representative[edge.first.second]];
            if (a != b) {
                edges[{std::min(a, b), std::max(a, b)}] += edge.second;
            }
        }
        edges_.swap(edges);
        retain_nodes(keep);
    }

    // Delete the nodes not in keep together with their edges.
    void forget(const std::vector<bool>& keep) {
        const std::vector<int> index = new_indices(keep);
        EdgeMap edges;
        for (const auto& edge : edges_) {
            const int a = edge.first.first, b = edge.first.second;
            if (keep[a] && keep[b]) {
                edges[{index[a], index[b]}] = edge.second;
            }
        }
        edges_.swap(edges);
        retain_nodes(keep);
    }

    // Index of every node after the nodes not in keep are removed.
    static std::vector<int> new_indices(const std::vector<bool>& keep) {
        std::vector<int> index(keep.size());
        int next = -1;
        for (std::size_t k = 0; k < keep.size(); ++k) {
            next += keep[k] ? 1 : 0;
            index[k] = next;
        }
        return index;
    }

    // Entries of values whose flag in keep is true, in their order.
    template <typename T>
    static std::vector<T> select(const std::vector<T>& values, const std::vector<bool>& keep) {
        std::vector<T> kept;
        for (std::size_t k = 0; k < values.size(); ++k) {
            if (keep[k]) {
                kept.push_back(values[k]);
            }
        }
        return kept;
    }

    // Keep the nodes in keep, in their order.
    void retain_nodes(const std::vector<bool>& keep) {
        nodes_ = select(nodes_, keep);
        support_ = select(support_, keep);
        birth_ = select(birth_, keep);
        last_win_ = select(last_win_, keep);
        last_runner_up_ = select(last_runner_up_, keep);
    }

    // ---------------------------------------------------------------------------------------------
    // Cluster extraction by persistent homology
    // ---------------------------------------------------------------------------------------------

    // Cluster label of every node, -1 for the nodes that reach no group.
    std::vector<int> extract_clusters() {
        if (nodes_.empty()) {
            throw std::logic_error("SOPPH: call fit with at least one sample before predict");
        }
        std::vector<bool> candidate;
        if (!candidate_mask(candidate)) {
            throw std::logic_error(
                "SOPPH: cluster extraction requires a node with support greater than one");
        }
        std::vector<int> candidates;
        for (std::size_t k = 0; k < candidate.size(); ++k) {
            if (candidate[k]) {
                candidates.push_back(static_cast<int>(k));
            }
        }
        const std::vector<std::vector<bool>> graph = candidate_graph(candidates);
        const std::vector<int> groups = local_ph_groups(candidates, graph);
        std::vector<int> group_of(nodes_.size(), -1);
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            group_of[candidates[i]] = groups[i];
        }
        const int group_count = *std::max_element(groups.begin(), groups.end()) + 1;
        const std::vector<int> labels = integrate_groups(group_of, group_count);
        n_active_nodes_ = static_cast<int>(
            std::count_if(labels.begin(), labels.end(), [](int label) { return label >= 0; }));
        n_clusters_ = *std::max_element(labels.begin(), labels.end()) + 1;
        return labels;
    }

    // Reciprocal nearest neighbours among the candidates that share a competition edge.
    // The neighbourhood is the k nearest with k = ceil(sqrt(log n)).
    std::vector<std::vector<bool>> candidate_graph(const std::vector<int>& candidates) const {
        const std::size_t count = candidates.size();
        const std::size_t k = std::min(
            count, static_cast<std::size_t>(std::ceil(std::sqrt(std::log(double(count))))));
        std::vector<std::vector<bool>> knn(count, std::vector<bool>(count, false));
        std::vector<double> distances(count);
        std::vector<std::size_t> order(count);
        for (std::size_t i = 0; i < count; ++i) {
            for (std::size_t j = 0; j < count; ++j) {
                distances[j] = i == j ? INF
                                      : weighted_squared_distance(nodes_[candidates[i]],
                                                                  nodes_[candidates[j]],
                                                                  weights_);
            }
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + k, order.end(),
                              [&distances](std::size_t a, std::size_t b) {
                                  return distances[a] < distances[b] ||
                                         (distances[a] == distances[b] && a < b);
                              });
            for (std::size_t n = 0; n < k; ++n) {
                knn[i][order[n]] = true;
            }
        }
        std::map<int, std::size_t> position;
        for (std::size_t i = 0; i < count; ++i) {
            position[candidates[i]] = i;
        }
        std::vector<std::vector<bool>> graph(count, std::vector<bool>(count, false));
        for (const auto& edge : edges_) {
            const auto a = position.find(edge.first.first);
            const auto b = position.find(edge.first.second);
            if (a != position.end() && b != position.end()) {
                const std::size_t i = a->second, j = b->second;
                graph[i][j] = graph[j][i] = knn[i][j] && knn[j][i];
            }
        }
        return graph;
    }

    static int find(std::vector<int>& root, int vertex) {
        while (root[vertex] != vertex) {
            root[vertex] = root[root[vertex]];
            vertex = root[vertex];
        }
        return vertex;
    }

    // Group the candidates around support peaks (superlevel-set PH of support).
    // Edges are added from the highest to the lowest level. Two components join unless both
    // peaks lie above the edge level. Equal-height plateaus join, and isolated candidates
    // form their own groups. Groups are numbered in the order of the indices of their peaks.
    std::vector<int> local_ph_groups(const std::vector<int>& candidates,
                                     const std::vector<std::vector<bool>>& adjacent) const {
        const int count = static_cast<int>(candidates.size());
        std::vector<double> height(count);
        for (int i = 0; i < count; ++i) {
            height[i] = support_[candidates[i]];
        }
        struct Edge {
            double level, length;
            int a, b;
        };
        std::vector<Edge> edges;
        for (int a = 0; a < count; ++a) {
            for (int b = a + 1; b < count; ++b) {
                if (adjacent[a][b]) {
                    edges.push_back({std::min(height[a], height[b]),
                                     std::sqrt(squared_distance(nodes_[candidates[a]],
                                                                nodes_[candidates[b]],
                                                                metric_)),
                                     a, b});
                }
            }
        }
        std::sort(edges.begin(), edges.end(), [](const Edge& x, const Edge& y) {
            if (x.level != y.level) return x.level > y.level;
            if (x.length != y.length) return x.length < y.length;
            if (x.a != y.a) return x.a < y.a;
            return x.b < y.b;
        });
        std::vector<int> root(count), mode(count);
        std::iota(root.begin(), root.end(), 0);
        std::iota(mode.begin(), mode.end(), 0);
        for (const Edge& edge : edges) {
            const int a = find(root, edge.a), b = find(root, edge.b);
            if (a == b || (height[mode[a]] > edge.level && height[mode[b]] > edge.level)) {
                continue;
            }
            root[b] = a;
            if (height[mode[b]] > height[mode[a]] ||
                (height[mode[b]] == height[mode[a]] && mode[b] < mode[a])) {
                mode[a] = mode[b];
            }
        }
        std::vector<int> components;
        for (int i = 0; i < count; ++i) {
            if (root[i] == i) {
                components.push_back(i);
            }
        }
        std::sort(components.begin(), components.end(),
                  [&mode](int x, int y) { return mode[x] < mode[y]; });
        std::vector<int> label(count, -1);
        for (std::size_t rank = 0; rank < components.size(); ++rank) {
            label[components[rank]] = static_cast<int>(rank);
        }
        std::vector<int> groups(count);
        for (int i = 0; i < count; ++i) {
            groups[i] = label[find(root, i)];
        }
        return groups;
    }

    // Effective number of the positive weights, rounded up.
    static std::size_t effective_number(const std::vector<double>& weights) {
        double total = 0.0;
        for (double w : weights) {
            if (w > 0.0) total += w;
        }
        if (total == 0.0) {
            return 0;
        }
        double entropy = 0.0;
        for (double w : weights) {
            if (w > 0.0) {
                const double share = w / total;
                entropy -= share * std::log(share);
            }
        }
        return static_cast<std::size_t>(std::ceil(std::exp(entropy)));
    }

    // Join the local groups into clusters and return the label of every node.
    // Groups and noncandidates are the vertices of a graph whose edges carry the competition
    // counts across their boundaries. A maximum spanning forest on these counts gives the
    // persistence rho = 1 - h_join / h_low of every split, with h_low the lower peak height and
    // h_join the edge count. The Ward gains of the splits are summed per level of persistence and
    // weighted by rho. The ceil(exp(entropy)) most persistent levels are cut.
    // Nodes in trees with no local group receive the label -1.
    std::vector<int> integrate_groups(const std::vector<int>& group_of, int group_count) const {
        const std::size_t size = nodes_.size();
        std::vector<int> vertex(size);
        int total = group_count;
        for (std::size_t k = 0; k < size; ++k) {
            vertex[k] = group_of[k] >= 0 ? group_of[k] : total++;
        }
        std::vector<double> mass(total, 0.0);
        for (std::size_t k = 0; k < size; ++k) {
            mass[vertex[k]] += support_[k];
        }
        // contract the local groups and sum the competition counts across every boundary
        std::map<std::pair<int, int>, std::pair<double, double>> joined;  // (flow, min length)
        for (const auto& edge : edges_) {
            const int a = edge.first.first, b = edge.first.second;
            const int row = vertex[a], col = vertex[b];
            if (row == col) {
                continue;
            }
            const double length =
                std::sqrt(squared_distance(nodes_[a], nodes_[b], metric_));
            auto entry = joined.emplace(std::make_pair(std::min(row, col), std::max(row, col)),
                                        std::make_pair(0.0, INF));
            entry.first->second.first += static_cast<double>(edge.second);
            entry.first->second.second = std::min(entry.first->second.second, length);
        }
        const std::size_t n_edges = joined.size();
        std::vector<int> rows, cols;
        std::vector<double> flow, min_length;
        for (const auto& entry : joined) {
            rows.push_back(entry.first.first);
            cols.push_back(entry.first.second);
            flow.push_back(entry.second.first);
            min_length.push_back(entry.second.second);
        }
        // Each cross-group encounter is a win for exactly one endpoint.
        std::vector<double> degree(total, 0.0);
        for (std::size_t e = 0; e < n_edges; ++e) {
            degree[rows[e]] += flow[e];
            degree[cols[e]] += flow[e];
        }
        // height is h_v^2 = max(M_v, E_v) (M_v + E_v) with the support M_v and the external
        // competition count E_v. edge_height is h_join^2.
        std::vector<double> height(total), edge_height(n_edges);
        for (int v = 0; v < total; ++v) {
            height[v] = std::max(mass[v], degree[v]) * (mass[v] + degree[v]);
        }
        for (std::size_t e = 0; e < n_edges; ++e) {
            edge_height[e] = flow[e] * flow[e];
        }
        std::vector<std::size_t> order(n_edges);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
            if (edge_height[x] != edge_height[y]) return edge_height[x] > edge_height[y];
            if (min_length[x] != min_length[y]) return min_length[x] < min_length[y];
            if (rows[x] != rows[y]) return rows[x] < rows[y];
            return cols[x] < cols[y];
        });
        std::vector<int> root(total);
        std::iota(root.begin(), root.end(), 0);
        std::vector<std::size_t> forest;
        std::vector<double> birth(n_edges, 0.0);
        std::vector<bool> active(total);
        for (int v = 0; v < total; ++v) {
            active[v] = v < group_count;
        }
        // maximum spanning forest on the competition counts (0-dimensional PH)
        for (std::size_t edge : order) {
            const int a = find(root, rows[edge]), b = find(root, cols[edge]);
            if (a == b) {
                continue;
            }
            forest.push_back(edge);
            if (active[a] && active[b]) {
                birth[edge] = std::min(height[a], height[b]);
            }
            height[a] = std::max(height[a], height[b]);
            root[b] = a;
            active[a] = active[a] || active[b];
        }
        // life is (h_low / h_join)^2, which increases with rho. Forest edges that join no two
        // groups have no birth and are contracted first.
        std::vector<double> life(n_edges);
        for (std::size_t e = 0; e < n_edges; ++e) {
            life[e] = birth[e] / edge_height[e];
        }
        std::vector<std::size_t> splits;
        std::iota(root.begin(), root.end(), 0);
        for (std::size_t edge : forest) {
            if (birth[edge] > 0) {
                splits.push_back(edge);
            } else {
                root[find(root, cols[edge])] = find(root, rows[edge]);
            }
        }
        std::stable_sort(splits.begin(), splits.end(),
                         [&life](std::size_t x, std::size_t y) { return life[x] < life[y]; });
        std::vector<int> region(size);
        for (std::size_t k = 0; k < size; ++k) {
            region[k] = find(root, vertex[k]);
        }
        std::vector<double> weight(total, 0.0);
        Matrix moment(total, std::vector<double>(dimension_, 0.0));
        for (std::size_t k = 0; k < size; ++k) {
            weight[region[k]] += support_[k];
            if (group_of[k] >= 0) {
                for (std::size_t f = 0; f < dimension_; ++f) {
                    moment[region[k]][f] += support_[k] * nodes_[k][f];
                }
            }
        }
        // The position of a region is the weighted mean of the candidates in its local group.
        for (int g = 0; g < group_count; ++g) {
            const int core = find(root, g);
            const double factor = weight[core] / mass[g];
            for (double& m : moment[core]) {
                m *= factor;
            }
        }
        // Ward gains of the splits, merged in increasing persistence and summed per level
        std::vector<double> levels, gains;
        for (std::size_t edge : splits) {
            if (levels.empty() || life[edge] != levels.back()) {
                levels.push_back(life[edge]);
                gains.push_back(0.0);
            }
            const int a = find(root, rows[edge]), b = find(root, cols[edge]);
            double squared = 0.0;
            for (std::size_t f = 0; f < dimension_; ++f) {
                const double delta =
                    (moment[a][f] / weight[a] - moment[b][f] / weight[b]) / metric_[f];
                squared += delta * delta;
            }
            gains.back() += ward(weight[a], weight[b], squared);
            weight[a] += weight[b];
            for (std::size_t f = 0; f < dimension_; ++f) {
                moment[a][f] += moment[b][f];
            }
            root[b] = a;
        }
        // rho = 1 - 1 / sqrt(level)
        std::vector<double> contribution(levels.size());
        for (std::size_t i = 0; i < levels.size(); ++i) {
            contribution[i] = gains[i] * (1.0 - 1.0 / std::sqrt(levels[i]));
        }
        const std::size_t count = std::min(levels.size(), effective_number(contribution));
        const double cutoff = count ? levels[levels.size() - count] : INF;
        std::iota(root.begin(), root.end(), 0);
        for (std::size_t edge : forest) {
            if (life[edge] < cutoff) {
                root[find(root, cols[edge])] = find(root, rows[edge]);
            }
        }
        std::vector<int> group_roots(group_count);
        for (int g = 0; g < group_count; ++g) {
            group_roots[g] = find(root, g);
        }
        std::vector<int> distinct(group_roots);
        std::sort(distinct.begin(), distinct.end());
        distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
        std::vector<int> labels(size);
        for (std::size_t k = 0; k < size; ++k) {
            const int r = find(root, vertex[k]);
            const auto it = std::lower_bound(distinct.begin(), distinct.end(), r);
            labels[k] = it != distinct.end() && *it == r ? static_cast<int>(it - distinct.begin())
                                                         : -1;
        }
        return labels;
    }
};

#endif  // SOPPH_HPP
