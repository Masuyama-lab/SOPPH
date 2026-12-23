// Copyright (c) 2025-2026 Naoki Masuyama
// SPDX-License-Identifier: MIT

// Evaluation metrics: ARI, AMI, class-matched F1, and class-incremental metrics.
//
// ARI and AMI follow scikit-learn (AMI: arithmetic mean of the two entropies as the normalizer,
// natural logarithm). Classes are matched to clusters by maximum overlap (Hungarian method).

#ifndef SOPPH_METRICS_HPP
#define SOPPH_METRICS_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace sopph_metrics {

const double NaN = std::numeric_limits<double>::quiet_NaN();

inline std::vector<int> unique_sorted(std::vector<int> values) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    return values;
}

inline std::size_t position(const std::vector<int>& sorted, int value) {
    return std::lower_bound(sorted.begin(), sorted.end(), value) - sorted.begin();
}

// Contingency table: rows follow the sorted labels of truth, columns those of prediction.
inline std::vector<std::vector<double>> contingency_table(const std::vector<int>& truth,
                                                          const std::vector<int>& prediction) {
    const std::vector<int> classes = unique_sorted(truth);
    const std::vector<int> clusters = unique_sorted(prediction);
    std::vector<std::vector<double>> table(classes.size(),
                                           std::vector<double>(clusters.size(), 0.0));
    for (std::size_t n = 0; n < truth.size(); ++n) {
        table[position(classes, truth[n])][position(clusters, prediction[n])] += 1.0;
    }
    return table;
}

inline double adjusted_rand_score(const std::vector<int>& truth,
                                  const std::vector<int>& prediction) {
    const auto table = contingency_table(truth, prediction);
    const double n = static_cast<double>(truth.size());
    std::vector<double> rows(table.size(), 0.0), cols(table[0].size(), 0.0);
    double sum_squares = 0.0;
    for (std::size_t i = 0; i < table.size(); ++i) {
        for (std::size_t j = 0; j < table[i].size(); ++j) {
            rows[i] += table[i][j];
            cols[j] += table[i][j];
            sum_squares += table[i][j] * table[i][j];
        }
    }
    double row_squares = 0.0, col_squares = 0.0;
    for (double r : rows) row_squares += r * r;
    for (double c : cols) col_squares += c * c;
    // pair confusion matrix
    const double tp = sum_squares - n;
    const double fp = col_squares - sum_squares;
    const double fn = row_squares - sum_squares;
    const double tn = n * n - fp - fn - sum_squares;
    if (fn == 0.0 && fp == 0.0) {
        return 1.0;
    }
    return 2.0 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn));
}

inline double adjusted_mutual_info_score(const std::vector<int>& truth,
                                         const std::vector<int>& prediction) {
    const auto table = contingency_table(truth, prediction);
    const std::size_t num_classes = table.size(), num_clusters = table[0].size();
    if (num_classes == 1 && num_clusters == 1) {
        return 1.0;
    }
    const std::size_t count = truth.size();
    const double n = static_cast<double>(count);
    std::vector<double> a(num_classes, 0.0), b(num_clusters, 0.0);
    for (std::size_t i = 0; i < num_classes; ++i) {
        for (std::size_t j = 0; j < num_clusters; ++j) {
            a[i] += table[i][j];
            b[j] += table[i][j];
        }
    }
    double mi = 0.0;
    for (std::size_t i = 0; i < num_classes; ++i) {
        for (std::size_t j = 0; j < num_clusters; ++j) {
            if (table[i][j] > 0.0) {
                mi += table[i][j] / n * std::log(n * table[i][j] / (a[i] * b[j]));
            }
        }
    }
    double h_true = 0.0, h_pred = 0.0;
    for (double x : a) h_true -= x / n * std::log(x / n);
    for (double x : b) h_pred -= x / n * std::log(x / n);
    // expected mutual information under the hypergeometric model
    std::vector<double> log_factorial(count + 1, 0.0);
    for (std::size_t k = 1; k <= count; ++k) {
        log_factorial[k] = log_factorial[k - 1] + std::log(static_cast<double>(k));
    }
    double emi = 0.0;
    for (double ai : a) {
        for (double bj : b) {
            const std::size_t ia = static_cast<std::size_t>(ai), ib = static_cast<std::size_t>(bj);
            const std::size_t low = std::max<std::size_t>(1, ia + ib > count ? ia + ib - count : 0);
            for (std::size_t nij = low; nij <= std::min(ia, ib); ++nij) {
                const double log_p = log_factorial[ia] + log_factorial[ib] +
                                     log_factorial[count - ia] + log_factorial[count - ib] -
                                     log_factorial[count] - log_factorial[nij] -
                                     log_factorial[ia - nij] - log_factorial[ib - nij] -
                                     log_factorial[count - ia - ib + nij];
                const double x = static_cast<double>(nij);
                emi += x / n * std::log(n * x / (ai * bj)) * std::exp(log_p);
            }
        }
    }
    double denominator = 0.5 * (h_true + h_pred) - emi;
    const double eps = std::numeric_limits<double>::epsilon();
    denominator = denominator < 0.0 ? std::min(denominator, -eps) : std::max(denominator, eps);
    return (mi - emi) / denominator;
}

// Assignment of rows to columns that maximizes the total score (Hungarian method).
// Returns the column of every row, -1 for rows left unassigned.
inline std::vector<int> max_assignment(const std::vector<std::vector<double>>& score) {
    const std::size_t rows = score.size(), cols = score[0].size();
    const bool transposed = rows > cols;
    const std::size_t n = transposed ? cols : rows, m = transposed ? rows : cols;
    auto cost = [&](std::size_t i, std::size_t j) {
        return transposed ? -score[j][i] : -score[i][j];
    };
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> u(n + 1, 0.0), v(m + 1, 0.0);
    std::vector<std::size_t> p(m + 1, 0), way(m + 1, 0);
    for (std::size_t i = 1; i <= n; ++i) {
        p[0] = i;
        std::size_t j0 = 0;
        std::vector<double> minv(m + 1, inf);
        std::vector<bool> used(m + 1, false);
        do {
            used[j0] = true;
            const std::size_t i0 = p[j0];
            double delta = inf;
            std::size_t j1 = 0;
            for (std::size_t j = 1; j <= m; ++j) {
                if (!used[j]) {
                    const double current = cost(i0 - 1, j - 1) - u[i0] - v[j];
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
            for (std::size_t j = 0; j <= m; ++j) {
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
            const std::size_t j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }
    std::vector<int> column(rows, -1);
    for (std::size_t j = 1; j <= m; ++j) {
        if (p[j] != 0) {
            if (transposed) {
                column[j - 1] = static_cast<int>(p[j] - 1);
            } else {
                column[p[j] - 1] = static_cast<int>(j - 1);
            }
        }
    }
    return column;
}

// Match classes to clusters by maximum overlap and return class-wise F1.
// Rows follow the given class order. Classes without a matched cluster receive F1 zero.
inline std::vector<double> matched_class_f1(const std::vector<int>& truth,
                                            const std::vector<int>& prediction,
                                            const std::vector<int>& classes) {
    const std::vector<int> clusters = unique_sorted(prediction);
    std::vector<std::vector<double>> overlap(classes.size(),
                                             std::vector<double>(clusters.size(), 0.0));
    for (std::size_t n = 0; n < truth.size(); ++n) {
        for (std::size_t c = 0; c < classes.size(); ++c) {
            if (truth[n] == classes[c]) {
                overlap[c][position(clusters, prediction[n])] += 1.0;
            }
        }
    }
    std::vector<double> row_sum(classes.size(), 0.0), col_sum(clusters.size(), 0.0);
    for (std::size_t c = 0; c < classes.size(); ++c) {
        for (std::size_t k = 0; k < clusters.size(); ++k) {
            row_sum[c] += overlap[c][k];
            col_sum[k] += overlap[c][k];
        }
    }
    const std::vector<int> column = max_assignment(overlap);
    std::vector<double> f1(classes.size(), 0.0);
    for (std::size_t c = 0; c < classes.size(); ++c) {
        if (column[c] >= 0) {
            f1[c] = 2.0 * overlap[c][column[c]] / (row_sum[c] + col_sum[column[c]]);
        }
    }
    return f1;
}

inline double mean(const std::vector<double>& values) {
    double total = 0.0;
    for (double v : values) total += v;
    return values.empty() ? NaN : total / static_cast<double>(values.size());
}

struct ContinualMetrics {
    double ari, ami, f1;
    double avg_incremental_ari, avg_incremental_ami, avg_incremental_f1;
    double bwt_ari, bwt_ami, bwt_f1;
};

// Final, average incremental, and backward-transfer metrics.
// phase_truth[j] and phase_predictions[j] hold the test labels and predictions after phase j.
// R[j][i] evaluates phase j on the test classes available after phase i.
inline ContinualMetrics compute_continual_metrics(
    const std::vector<int>& class_order, const std::vector<std::vector<int>>& phase_truth,
    const std::vector<std::vector<int>>& phase_predictions) {
    const std::size_t count = class_order.size();
    std::vector<std::vector<double>> r_ari(count, std::vector<double>(count, NaN));
    std::vector<std::vector<double>> r_ami = r_ari, class_f1 = r_ari;
    for (std::size_t phase = 0; phase < count; ++phase) {
        const std::vector<int>& truth = phase_truth[phase];
        const std::vector<int>& prediction = phase_predictions[phase];
        const std::vector<int> seen(class_order.begin(), class_order.begin() + phase + 1);
        const std::vector<double> f1 = matched_class_f1(truth, prediction, seen);
        for (std::size_t c = 0; c <= phase; ++c) {
            class_f1[phase][c] = f1[c];
        }
        for (std::size_t prefix = 1; prefix <= phase; ++prefix) {
            std::vector<int> included_truth, included_prediction;
            for (std::size_t n = 0; n < truth.size(); ++n) {
                if (std::find(class_order.begin(), class_order.begin() + prefix + 1, truth[n]) !=
                    class_order.begin() + prefix + 1) {
                    included_truth.push_back(truth[n]);
                    included_prediction.push_back(prediction[n]);
                }
            }
            r_ari[phase][prefix] = adjusted_rand_score(included_truth, included_prediction);
            r_ami[phase][prefix] = adjusted_mutual_info_score(included_truth, included_prediction);
        }
    }
    std::vector<double> diag_ari, diag_ami, diag_f1, bwt_ari, bwt_ami, bwt_f1;
    for (std::size_t phase = 1; phase < count; ++phase) {
        diag_ari.push_back(r_ari[phase][phase]);
        diag_ami.push_back(r_ami[phase][phase]);
        const auto& row = class_f1[phase];
        diag_f1.push_back(mean(std::vector<double>(row.begin(), row.begin() + phase + 1)));
    }
    for (std::size_t phase = 1; phase + 1 < count; ++phase) {
        bwt_ari.push_back(r_ari[count - 1][phase] - r_ari[phase][phase]);
        bwt_ami.push_back(r_ami[count - 1][phase] - r_ami[phase][phase]);
    }
    for (std::size_t c = 0; c + 1 < count; ++c) {
        bwt_f1.push_back(class_f1[count - 1][c] - class_f1[c][c]);
    }
    ContinualMetrics metrics;
    metrics.ari = r_ari[count - 1][count - 1];
    metrics.ami = r_ami[count - 1][count - 1];
    metrics.f1 = mean(std::vector<double>(class_f1[count - 1].begin(), class_f1[count - 1].end()));
    metrics.avg_incremental_ari = mean(diag_ari);
    metrics.avg_incremental_ami = mean(diag_ami);
    metrics.avg_incremental_f1 = mean(diag_f1);
    metrics.bwt_ari = count >= 3 ? mean(bwt_ari) : NaN;
    metrics.bwt_ami = count >= 3 ? mean(bwt_ami) : NaN;
    metrics.bwt_f1 = mean(bwt_f1);
    return metrics;
}

}  // namespace sopph_metrics

#endif  // SOPPH_METRICS_HPP
