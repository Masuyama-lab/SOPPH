# Copyright (c) 2025-2026 Naoki Masuyama
# SPDX-License-Identifier: MIT

"""Run class-incremental SOPPH experiments on held-out samples."""

import argparse
import os
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
from sklearn.model_selection import train_test_split

from sopph import SOPPH
from sopph_metrics import compute_continual_metrics

# Load dataset ============
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datasets")
DATA_FILE, DATASET_NAME = os.path.join(DATA_DIR, "iris.csv"), "Iris"
# DATA_FILE, DATASET_NAME = os.path.join(DATA_DIR, "optdigits.csv"), "OptDigits"


def load_csv(path):
    """Features and class labels of a CSV file with the class label in the last column."""
    table = np.loadtxt(path, delimiter=",", ndmin=2)
    return table[:, :-1], table[:, -1].astype(int)


def prepare_class_split(target, seed):
    """Split each class into 80% training and 20% test samples."""
    rng = np.random.RandomState(seed)
    classes = np.unique(target)
    train_indices, test_indices = [], []
    for label in classes:
        train, test = train_test_split(
            np.flatnonzero(target == label), test_size=0.2, random_state=rng
        )
        train_indices.append(train)
        test_indices.append(test)
    return classes, train_indices, test_indices


def run_trial(seed, data, target, classes, train_indices, test_indices):
    rng = np.random.RandomState(seed)
    class_positions = rng.permutation(classes.size)
    training_order = [indices[rng.permutation(indices.size)] for indices in train_indices]
    model = SOPPH()
    seen_test_indices = []
    phase_test_indices, phase_predictions = [], []
    fit_seconds = predict_seconds = 0.0

    for position in class_positions:
        training_data = data[training_order[position]]
        start = time.perf_counter()
        model.fit(training_data)
        fit_seconds += time.perf_counter() - start
        seen_test_indices.append(test_indices[position])
        indices = np.concatenate(seen_test_indices)
        test_data = data[indices]
        start = time.perf_counter()
        prediction = model.predict(test_data)
        predict_seconds += time.perf_counter() - start
        phase_test_indices.append(indices)
        phase_predictions.append(prediction)

    class_order = classes[class_positions]
    result = {
        "seed": int(seed),
        "class_order": class_order,
        "train_indices": np.concatenate([training_order[position] for position in class_positions]),
        "test_indices": phase_test_indices[-1],
        "phase_test_indices": phase_test_indices,
        "phase_predictions": phase_predictions,
        "stored_nodes": model.n_nodes_,
        "active_nodes": model.n_active_nodes_,
        "clusters": model.n_clusters_,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
    }
    result.update(
        compute_continual_metrics(target, class_order, phase_test_indices, phase_predictions)
    )
    return result


def main(data, target, *, dataset_name="dataset", seed=0, trials=30, jobs=10):
    """Evaluate class-incremental learning with a shared per-class held-out split.

    Inputs contain at least two classes with three or more samples per class.
    Each trial changes the class order and the training order within each class.
    """
    data = np.asarray(data, dtype=np.float64)
    target = np.asarray(target).ravel()
    classes, train_indices, test_indices = prepare_class_split(target, seed)
    print(f"\nSOPPH held-out: dataset={dataset_name}, seed={seed}, trials={trials}", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs)(
            delayed(run_trial)(trial_seed, data, target, classes, train_indices, test_indices)
            for trial_seed in range(seed, seed + trials)
        )
    fields = (
        "stored_nodes", "active_nodes", "clusters", "fit_seconds", "predict_seconds",
        "ari", "ami", "f1", "avg_incremental_ari", "avg_incremental_ami", "avg_incremental_f1",
        "bwt_ari", "bwt_ami", "bwt_f1",
    )
    for field in fields:
        values = np.array([result[field] for result in results])
        if field in ("bwt_ari", "bwt_ami") and np.isnan(values).all():
            summary = "undefined"
        else:
            summary = f"{values.mean():.4f}"
            if values.size > 1:
                summary += f" ± {values.std(ddof=1):.4f}"
        print(f"{field:>28}: {summary}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run held-out SOPPH experiments.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    data, target = load_csv(DATA_FILE)
    main(data, target, dataset_name=DATASET_NAME, seed=args.seed, trials=args.trials,
         jobs=args.jobs)
