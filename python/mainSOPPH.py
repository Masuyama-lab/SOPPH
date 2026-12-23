# Copyright (c) 2025-2026 Naoki Masuyama
# SPDX-License-Identifier: MIT

"""Evaluate stationary and class-incremental SOPPH cluster partitions."""

import argparse
import os
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from sopph import SOPPH
from sopph_metrics import matched_class_f1

# Load dataset ============
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datasets")
DATA_FILE, DATASET_NAME = os.path.join(DATA_DIR, "iris.csv"), "Iris"
# DATA_FILE, DATASET_NAME = os.path.join(DATA_DIR, "optdigits.csv"), "OptDigits"


def load_csv(path):
    """Features and class labels of a CSV file with the class label in the last column."""
    table = np.loadtxt(path, delimiter=",", ndmin=2)
    return table[:, :-1], table[:, -1].astype(int)


def run_trial(seed, data, target, setting):
    rng = np.random.RandomState(seed)
    if setting == "stationary":
        order = rng.permutation(data.shape[0])
        batches = [(data[order], target[order])]
    elif setting == "nonstationary":
        class_order = rng.permutation(np.unique(target))
        batches = []
        for label in class_order:
            indices = np.flatnonzero(target == label)
            indices = indices[rng.permutation(indices.size)]
            batches.append((data[indices], target[indices]))
    else:
        raise ValueError(f"Unknown setting: {setting}")

    model = SOPPH()
    seen_data = []
    seen_target = []
    phase_scores = []
    fit_seconds = predict_seconds = 0.0
    for phase, (batch_data, batch_target) in enumerate(batches):
        start = time.perf_counter()
        model.fit(batch_data)
        fit_seconds += time.perf_counter() - start
        seen_data.append(batch_data)
        seen_target.append(batch_target)
        inputs = np.concatenate(seen_data)
        truth = np.concatenate(seen_target)
        start = time.perf_counter()
        predicted = model.predict(inputs)
        predict_seconds += time.perf_counter() - start
        if setting == "nonstationary" and phase == 0:
            ari = ami = np.nan
        else:
            ari = adjusted_rand_score(truth, predicted)
            ami = adjusted_mutual_info_score(truth, predicted)
        f1 = matched_class_f1(truth, predicted, np.unique(truth)).mean()
        phase_scores.append((ari, ami, f1))

    result = {
        "seed": int(seed),
        "stored_nodes": model.n_nodes_,
        "active_nodes": model.n_active_nodes_,
        "clusters": model.n_clusters_,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "ari": float(phase_scores[-1][0]),
        "ami": float(phase_scores[-1][1]),
        "f1": float(phase_scores[-1][2]),
        "phase_scores": phase_scores,
    }
    if setting == "nonstationary":
        average_scores = np.asarray(phase_scores[1:]).mean(axis=0)
        result.update(
            avg_incremental_ari=float(average_scores[0]),
            avg_incremental_ami=float(average_scores[1]),
            avg_incremental_f1=float(average_scores[2]),
        )
    return result


def run_experiment(data, target, setting, trial_seeds, jobs):
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=jobs)(
            delayed(run_trial)(seed, data, target, setting)
            for seed in trial_seeds
        )


def main(
    data,
    target,
    *,
    dataset_name="dataset",
    setting="nonstationary",
    seed=0,
    trials=30,
    jobs=10,
):
    """Evaluate cluster partitions on the observations used to fit SOPPH."""
    data = np.asarray(data, dtype=np.float64)
    target = np.asarray(target).ravel()

    settings = ("nonstationary", "stationary") if setting == "both" else (setting,)
    trial_seeds = range(seed, seed + trials)
    metrics = (
        "stored_nodes",
        "active_nodes",
        "clusters",
        "fit_seconds",
        "predict_seconds",
        "ari",
        "ami",
        "f1",
    )
    all_results = {}
    for setting in settings:
        print(
            f"\nSOPPH clustering: dataset={dataset_name}, "
            f"setting={setting}, seed={seed}, trials={trials}",
            flush=True,
        )
        results = run_experiment(data, target, setting, trial_seeds, jobs)
        all_results[setting] = results
        fields = metrics
        if setting == "nonstationary":
            fields += (
                "avg_incremental_ari",
                "avg_incremental_ami",
                "avg_incremental_f1",
            )
        for field in fields:
            values = np.array([result[field] for result in results])
            summary = f"{values.mean():.4f}"
            if values.size > 1:
                summary += f" ± {values.std(ddof=1):.4f}"
            print(f"{field:>28}: {summary}")
        print()
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SOPPH clustering experiments.")
    parser.add_argument("--setting", choices=("nonstationary", "stationary", "both"),
                        default="nonstationary")
    parser.add_argument("--seed", type=int, default=0,
                        help="base seed for shuffling and trial seeds")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    data, target = load_csv(DATA_FILE)
    main(
        data,
        target,
        dataset_name=DATASET_NAME,
        setting=args.setting,
        seed=args.seed,
        trials=args.trials,
        jobs=args.jobs,
    )
