# Copyright (c) 2025-2026 Naoki Masuyama
# SPDX-License-Identifier: MIT

"""Cluster matching and metrics for class-incremental evaluation."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score


def matched_class_f1(target, prediction, classes):
    """Match classes to clusters by maximum overlap and return class-wise F1.

    Rows follow the given class order; columns follow sorted cluster labels.
    Classes without a matched cluster receive F1 zero.
    """
    clusters, inverse = np.unique(prediction, return_inverse=True)
    overlap = np.array([
        np.bincount(inverse[target == label], minlength=clusters.size)
        for label in classes
    ])
    rows, columns = linear_sum_assignment(overlap, maximize=True)
    class_f1 = np.zeros(classes.size)
    class_f1[rows] = (
        2.0 * overlap[rows, columns]
        / (overlap.sum(axis=1)[rows] + overlap.sum(axis=0)[columns])
    )
    return class_f1


def compute_continual_metrics(target, class_order, phase_test_indices, phase_predictions):
    """Compute final, average incremental, and backward-transfer metrics.

    Each prediction array corresponds to its phase's cumulative test indices.
    R[j, i] evaluates phase j on the test classes available after phase i.
    R-based transfer measures changes among past classes; matched F1 also
    reflects merges with classes introduced later.
    """
    target = np.asarray(target).ravel()
    class_order = np.asarray(class_order)
    count = class_order.size
    r_ari = np.full((count, count), np.nan)
    r_ami = np.full((count, count), np.nan)
    class_f1 = np.full((count, count), np.nan)

    for phase, (indices, prediction) in enumerate(zip(phase_test_indices, phase_predictions)):
        truth = target[indices]
        prediction = np.asarray(prediction)
        class_f1[phase, :phase + 1] = matched_class_f1(
            truth, prediction, class_order[:phase + 1]
        )
        for prefix in range(1, phase + 1):
            included = np.isin(truth, class_order[:prefix + 1])
            r_ari[phase, prefix] = adjusted_rand_score(truth[included], prediction[included])
            r_ami[phase, prefix] = adjusted_mutual_info_score(truth[included], prediction[included])

    phase_scores = np.column_stack([
        np.diag(r_ari),
        np.diag(r_ami),
        [class_f1[phase, :phase + 1].mean() for phase in range(count)],
    ])
    average = phase_scores[1:].mean(axis=0)
    bwt_ari = (r_ari[-1, 1:-1] - np.diag(r_ari)[1:-1]).mean() if count >= 3 else np.nan
    bwt_ami = (r_ami[-1, 1:-1] - np.diag(r_ami)[1:-1]).mean() if count >= 3 else np.nan
    bwt_f1 = (class_f1[-1, :-1] - np.diag(class_f1)[:-1]).mean()
    return {
        "ari": float(phase_scores[-1, 0]),
        "ami": float(phase_scores[-1, 1]),
        "f1": float(phase_scores[-1, 2]),
        "avg_incremental_ari": float(average[0]),
        "avg_incremental_ami": float(average[1]),
        "avg_incremental_f1": float(average[2]),
        "bwt_ari": float(bwt_ari),
        "bwt_ami": float(bwt_ami),
        "bwt_f1": float(bwt_f1),
        "phase_scores": phase_scores,
        "r_ari": r_ari,
        "r_ami": r_ami,
        "class_f1": class_f1,
    }
