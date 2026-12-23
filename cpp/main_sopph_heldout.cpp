// Copyright (c) 2025-2026 Naoki Masuyama
// SPDX-License-Identifier: MIT

// Run class-incremental SOPPH experiments on held-out samples.
//
//     ./main_sopph_heldout [--seed 0] [--trials 30]
//
// Every class is split once into 80% training and 20% test samples. Each trial changes the class
// order and the training order within each class.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "sopph.hpp"
#include "sopph_metrics.hpp"

using Matrix = std::vector<std::vector<double>>;

// Load dataset ============
const std::string DATA_FILE = "../datasets/iris.csv";
const std::string DATASET_NAME = "Iris";
// const std::string DATA_FILE = "../datasets/optdigits.csv";
// const std::string DATASET_NAME = "OptDigits";

// Every line of the file holds the features of one sample and its class label in the last column.
bool load_csv(const std::string& path, Matrix& data, std::vector<int>& target) {
    std::ifstream file(path);
    if (!file) {
        return false;
    }
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }
        std::vector<double> row;
        std::stringstream fields(line);
        std::string field;
        while (std::getline(fields, field, ',')) {
            row.push_back(std::strtod(field.c_str(), nullptr));
        }
        target.push_back(static_cast<int>(row.back()));
        row.pop_back();
        data.push_back(row);
    }
    return true;
}

// Random permutation of 0, ..., n - 1.
std::vector<std::size_t> permutation(std::size_t n, std::mt19937& rng) {
    std::vector<std::size_t> order(n);
    for (std::size_t i = 0; i < n; ++i) {
        order[i] = i;
    }
    std::shuffle(order.begin(), order.end(), rng);
    return order;
}

const std::vector<std::string> FIELDS = {
    "stored_nodes",   "active_nodes",   "clusters",           "fit_seconds",
    "predict_seconds",     "ari",                 "ami",                "f1",
    "avg_incremental_ari", "avg_incremental_ami", "avg_incremental_f1", "bwt_ari",
    "bwt_ami",             "bwt_f1"};

// Values of FIELDS for one trial.
std::vector<double> run_trial(int seed, const Matrix& data, const std::vector<int>& target,
                              const std::vector<int>& classes,
                              const std::vector<std::vector<std::size_t>>& train_indices,
                              const std::vector<std::vector<std::size_t>>& test_indices) {
    std::mt19937 rng(seed);
    const std::vector<std::size_t> class_positions = permutation(classes.size(), rng);
    std::vector<std::vector<std::size_t>> training_order;
    for (const std::vector<std::size_t>& indices : train_indices) {
        training_order.emplace_back();
        for (std::size_t i : permutation(indices.size(), rng)) {
            training_order.back().push_back(indices[i]);
        }
    }

    SOPPH model;
    Matrix test_data;
    std::vector<int> test_target, class_order;
    std::vector<std::vector<int>> phase_truth, phase_predictions;
    double fit_seconds = 0.0, predict_seconds = 0.0;
    for (std::size_t position : class_positions) {
        Matrix training_data;
        for (std::size_t n : training_order[position]) {
            training_data.push_back(data[n]);
        }
        auto start = std::chrono::steady_clock::now();
        model.fit(training_data);
        fit_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                           .count();
        for (std::size_t n : test_indices[position]) {
            test_data.push_back(data[n]);
            test_target.push_back(target[n]);
        }
        start = std::chrono::steady_clock::now();
        phase_predictions.push_back(model.predict(test_data));
        predict_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                               .count();
        phase_truth.push_back(test_target);
        class_order.push_back(classes[position]);
    }

    const sopph_metrics::ContinualMetrics m =
        sopph_metrics::compute_continual_metrics(class_order, phase_truth, phase_predictions);
    return {static_cast<double>(model.n_nodes()),
            static_cast<double>(model.n_active_nodes()),
            static_cast<double>(model.n_clusters()),
            fit_seconds,
            predict_seconds,
            m.ari,
            m.ami,
            m.f1,
            m.avg_incremental_ari,
            m.avg_incremental_ami,
            m.avg_incremental_f1,
            m.bwt_ari,
            m.bwt_ami,
            m.bwt_f1};
}

int main(int argc, char** argv) {
    int seed = 0;
    int trials = 30;
    for (int a = 1; a + 1 < argc; a += 2) {
        const std::string option = argv[a];
        if (option == "--seed") {
            seed = std::atoi(argv[a + 1]);
        } else if (option == "--trials") {
            trials = std::atoi(argv[a + 1]);
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", option.c_str());
            return 1;
        }
    }

    Matrix data;
    std::vector<int> target;
    if (!load_csv(DATA_FILE, data, target)) {
        std::fprintf(stderr, "Cannot open %s\n", DATA_FILE.c_str());
        return 1;
    }

    // Split each class into 80% training and 20% test samples.
    std::mt19937 rng(seed);
    const std::set<int> label_set(target.begin(), target.end());
    const std::vector<int> classes(label_set.begin(), label_set.end());
    std::vector<std::vector<std::size_t>> train_indices, test_indices;
    for (int label : classes) {
        std::vector<std::size_t> indices;
        for (std::size_t n = 0; n < target.size(); ++n) {
            if (target[n] == label) {
                indices.push_back(n);
            }
        }
        const std::size_t num_test = static_cast<std::size_t>(std::ceil(0.2 * indices.size()));
        const std::vector<std::size_t> order = permutation(indices.size(), rng);
        test_indices.emplace_back();
        train_indices.emplace_back();
        for (std::size_t i = 0; i < order.size(); ++i) {
            (i < num_test ? test_indices : train_indices).back().push_back(indices[order[i]]);
        }
    }

    std::printf("\nSOPPH held-out: dataset=%s, seed=%d, trials=%d\n", DATASET_NAME.c_str(), seed,
                trials);
    std::vector<std::vector<double>> results;
    for (int t = seed; t < seed + trials; ++t) {
        results.push_back(run_trial(t, data, target, classes, train_indices, test_indices));
    }
    for (std::size_t v = 0; v < FIELDS.size(); ++v) {
        double mean = 0.0;
        bool defined = false;
        for (const std::vector<double>& r : results) {
            mean += r[v];
            defined = defined || !std::isnan(r[v]);
        }
        if (!defined && (FIELDS[v] == "bwt_ari" || FIELDS[v] == "bwt_ami")) {
            std::printf("%28s: undefined\n", FIELDS[v].c_str());
            continue;
        }
        mean /= trials;
        std::printf("%28s: %.4f", FIELDS[v].c_str(), mean);
        if (trials > 1) {
            double variance = 0.0;
            for (const std::vector<double>& r : results) {
                variance += (r[v] - mean) * (r[v] - mean);
            }
            std::printf(" ± %.4f", std::sqrt(variance / (trials - 1)));
        }
        std::printf("\n");
    }
    return 0;
}
