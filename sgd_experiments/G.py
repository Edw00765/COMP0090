"""
Experiment G: Gradient noise under multiclass cross-entropy.
We extend the comparison to all ten CIFAR-10H classes and apply
label smoothing to obtain finite logits for every class.
We compare smoothed individual votes with smoothed mean labels
to test whether the gradient noise difference persists in classification.
"""
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sgd_experiments.linear_solution import solve


def prepare(Z, counts, ids, *, smoothing=0.1) -> dict:
    alpha = float(smoothing)
    if not 0 < alpha < 1:
        raise ValueError("G requires smoothing strictly between zero and one.")

    features = np.asarray(Z, dtype=np.float64)
    vote_table = np.asarray(counts)
    image_ids = np.asarray(ids)

    if (features.ndim != 2 or not features.size or not np.isfinite(features).all()
            or vote_table.shape != (len(features), 10) or image_ids.shape != (len(features),)):
        raise ValueError("G requires finite features (N,d), vote counts (N,10) and IDs (N,).")
    if not np.isfinite(vote_table).all() or (vote_table < 0).any() or (vote_table != np.floor(vote_table)).any():
        raise ValueError("G requires nonnegative integer vote counts.")

    totals = vote_table.sum(axis=1, dtype=np.float64)
    if (totals == 0).any():
        raise ValueError("Every image must have at least one vote.")

    image_weights = totals / totals.sum()
    vote_shares = vote_table / totals[:, None]
    keep_fraction = 1.0 - alpha
    soft_labels = keep_fraction * vote_shares + alpha / vote_table.shape[1]
    if (soft_labels <= 0).any():
        raise ValueError("G smoothing is too small for finite logits in float64.")

    centred_logits = np.log(soft_labels)
    centred_logits -= centred_logits.mean(axis=1, keepdims=True)
    readout, rank, _ = solve(features, centred_logits)
    if rank != len(features):
        raise ValueError(f"G requires a full-row-rank design; got rank {rank} of {len(features)}.")

    scores = features @ readout
    log_total = np.logaddexp.reduce(scores, axis=1, keepdims=True)
    log_probs = scores - log_total
    fitted_probs = np.exp(log_probs)

    mean_ce = -image_weights @ np.sum(soft_labels * log_probs, axis=1)
    one_vote_ce = -keep_fraction * log_probs - alpha * log_probs.mean(axis=1, keepdims=True)
    vote_ce = (vote_table * one_vote_ce).sum() / totals.sum()
    prob_diff = fitted_probs - soft_labels
    max_diff = float(np.max(np.abs(prob_diff)))
    grad_norm = float(np.linalg.norm(features.T @ (image_weights[:, None] * prob_diff)))
    ce_gap = vote_ce - mean_ce
    if not (max_diff <= 1e-8 and grad_norm <= 1e-8 and abs(ce_gap) <= 1e-10):
        raise ArithmeticError(
            f"G fit check failed: residual={max_diff:g}, gradient norm={grad_norm:g}, loss gap={ce_gap:g}."
        )

    return {
        "Z": features, "counts": vote_table, "ids": image_ids, "theta": readout,
        "prediction": fitted_probs, "targets": soft_labels, "vote_scale": keep_fraction,
        "smoothing": alpha, "rank": int(rank), "loss_mean": float(mean_ce),
        "loss_vote": float(vote_ce), "loss_gap_theory": 0.0,
        "max_residual": max_diff, "full_gradient_norm": grad_norm,
    }


def main(argv=None):
    from sgd_experiments.vote_runner import standalone

    return standalone("G", argv)


if __name__ == "__main__":
    main()
