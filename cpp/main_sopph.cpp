// Copyright (c) 2025-2026 Naoki Masuyama
// SPDX-License-Identifier: MIT

// Evaluate stationary and class-incremental SOPPH cluster partitions.
//
//     ./main_sopph [--setting nonstationary|stationary|both] [--seed 0] [--trials 30]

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
    "stored_nodes",   "active_nodes",  "clusters", "fit_seconds",
    "predict_seconds",     "ari",                "ami",      "f1",
    "avg_incremental_ari", "avg_incremental_ami", "avg_incremental_f1"};

// Values of FIELDS for one trial (the last three only in the nonstationary setting).
std::vector<double> run_trial(int seed, const Matrix& data, const std::vector<int>& target,
                 const std::string& setting) {
    std::mt19937 rng(seed);
    std::vector<std::vector<std::size_t>> batches;
    if (setting == "stationary") {
        batches.push_back(permutation(data.size(), rng));
    } else {
        const std::set<int> label_set(target.begin(), target.end());
        const std::vector<int> labels(label_set.begin(), label_set.end());
        for (std::size_t c : permutation(labels.size(), rng)) {
            std::vector<std::size_t> indices;
            for (std::size_t n = 0; n < target.size(); ++n) {
                if (target[n] == labels[c]) {
                    indices.push_back(n);
                }
            }
            std::vector<std::size_t> shuffled;
            for (std::size_t i : permutation(indices.size(), rng)) {
                shuffled.push_back(indices[i]);
            }
            batches.push_back(shuffled);
        }
    }

    SOPPH model;
    Matrix inputs;
    std::vector<int> truth;
    std::vector<double> phase_ari, phase_ami, phase_f1;
    double fit_seconds = 0.0, predict_seconds = 0.0;
    for (std::size_t phase = 0; phase < batches.size(); ++phase) {
        Matrix batch;
        for (std::size_t n : batches[phase]) {
            batch.push_back(data[n]);
            inputs.push_back(data[n]);
            truth.push_back(target[n]);
        }
        auto start = std::chrono::steady_clock::now();
        model.fit(batch);
        fit_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                           .count();
        start = std::chrono::steady_clock::now();
        const std::vector<int> predicted = model.predict(inputs);
        predict_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                               .count();
        if (setting == "nonstationary" && phase == 0) {
            phase_ari.push_back(sopph_metrics::NaN);
            phase_ami.push_back(sopph_metrics::NaN);
        } else {
            phase_ari.push_back(sopph_metrics::adjusted_rand_score(truth, predicted));
            phase_ami.push_back(sopph_metrics::adjusted_mutual_info_score(truth, predicted));
        }
        const std::vector<int> classes = sopph_metrics::unique_sorted(truth);
        phase_f1.push_back(
            sopph_metrics::mean(sopph_metrics::matched_class_f1(truth, predicted, classes)));
    }

    std::vector<double> result = {static_cast<double>(model.n_nodes()),
                                  static_cast<double>(model.n_active_nodes()),
                                  static_cast<double>(model.n_clusters()),
                                  fit_seconds,
                                  predict_seconds,
                                  phase_ari.back(),
                                  phase_ami.back(),
                                  phase_f1.back()};
    if (setting == "nonstationary") {
        result.push_back(sopph_metrics::mean({phase_ari.begin() + 1, phase_ari.end()}));
        result.push_back(sopph_metrics::mean({phase_ami.begin() + 1, phase_ami.end()}));
        result.push_back(sopph_metrics::mean({phase_f1.begin() + 1, phase_f1.end()}));
    }
    return result;
}

int main(int argc, char** argv) {
    std::string setting = "nonstationary";
    int seed = 0;
    int trials = 30;
    for (int a = 1; a + 1 < argc; a += 2) {
        const std::string option = argv[a];
        if (option == "--setting") {
            setting = argv[a + 1];
        } else if (option == "--seed") {
            seed = std::atoi(argv[a + 1]);
        } else if (option == "--trials") {
            trials = std::atoi(argv[a + 1]);
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", option.c_str());
            return 1;
        }
    }
    if (setting != "nonstationary" && setting != "stationary" && setting != "both") {
        std::fprintf(stderr, "Unknown setting: %s\n", setting.c_str());
        return 1;
    }

    Matrix data;
    std::vector<int> target;
    if (!load_csv(DATA_FILE, data, target)) {
        std::fprintf(stderr, "Cannot open %s\n", DATA_FILE.c_str());
        return 1;
    }

    std::vector<std::string> settings;
    if (setting == "both") {
        settings = {"nonstationary", "stationary"};
    } else {
        settings = {setting};
    }
    for (const std::string& current : settings) {
        std::printf("\nSOPPH clustering: dataset=%s, setting=%s, seed=%d, trials=%d\n",
                    DATASET_NAME.c_str(), current.c_str(), seed, trials);
        std::vector<std::vector<double>> results;
        for (int t = seed; t < seed + trials; ++t) {
            results.push_back(run_trial(t, data, target, current));
        }
        const std::size_t num_fields = results[0].size();
        for (std::size_t v = 0; v < num_fields; ++v) {
            double mean = 0.0;
            for (const std::vector<double>& r : results) {
                mean += r[v];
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
        std::printf("\n");
    }
    return 0;
}
