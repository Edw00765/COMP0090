"""
Experiment F: Gradient noise under binary cross-entropy.
We select CIFAR-10H images with conflicting cat and non-cat votes
and fit the readout to the empirical log-odds of each image.
We compare individual votes and mean labels to test whether identical
loss functions can produce different gradient noise at the same minimum.
"""
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sgd_experiments.linear_solution import solve


def prepare(Z, counts, ids, *, smoothing=0.1) -> dict:
    del smoothing
    features = np.asarray(Z, dtype=np.float64)
    vote_table = np.asarray(counts)
    image_ids = np.asarray(ids)

    if (features.ndim != 2 or not features.size or not np.isfinite(features).all()
            or vote_table.shape != (len(features), 10) or image_ids.shape != (len(features),)):
        raise ValueError("F requires finite features (N,d), vote counts (N,10) and IDs (N,).")
    if not np.isfinite(vote_table).all() or (vote_table < 0).any() or (vote_table != np.floor(vote_table)).any():
        raise ValueError("F requires nonnegative integer vote counts.")

    totals = vote_table.sum(axis=1, dtype=np.float64)
    if (totals == 0).any():
        raise ValueError("Every image must have at least one vote.")

    cat_votes = vote_table[:, 3].astype(np.float64)
    mixed = (cat_votes > 0) & (cat_votes < totals)
    if not mixed.any():
        raise ValueError("F requires at least one image with 0 < p_cat < 1.")

    features = features[mixed]
    vote_table = vote_table[mixed]
    image_ids = image_ids[mixed]
    totals = totals[mixed]
    cat_votes = cat_votes[mixed]
    other_votes = totals - cat_votes
    cat_share = cat_votes / totals
    image_weights = totals / totals.sum()

    log_odds = np.log(cat_votes) - np.log(other_votes)
    readout, rank, _ = solve(features, log_odds[:, None])
    if rank != len(features):
        raise ValueError(f"F requires a full-row-rank design; got rank {rank} of {len(features)}.")

    scores = (features @ readout)[:, 0]
    cat_loss = np.logaddexp(0., -scores)
    other_loss = np.logaddexp(0., scores)
    fitted_prob = np.exp(-cat_loss)

    mean_bce = image_weights @ (cat_share * cat_loss + (1 - cat_share) * other_loss)
    vote_bce = (cat_votes @ cat_loss + other_votes @ other_loss) / totals.sum()
    prob_diff = fitted_prob - cat_share
    max_diff = float(np.max(np.abs(prob_diff)))
    grad_norm = float(np.linalg.norm(features.T @ (image_weights * prob_diff)))
    bce_gap = vote_bce - mean_bce
    if not (max_diff <= 1e-8 and grad_norm <= 1e-8 and abs(bce_gap) <= 1e-10):
        raise ArithmeticError(
            f"F fit check failed: residual={max_diff:g}, gradient norm={grad_norm:g}, loss gap={bce_gap:g}."
        )

    return {
        "Z": features, "counts": vote_table, "ids": image_ids, "theta": readout,
        "prediction": fitted_prob[:, None], "targets": cat_share[:, None],
        "vote_scale": 1.0, "smoothing": 0.0, "rank": int(rank),
        "loss_mean": float(mean_bce), "loss_vote": float(vote_bce),
        "loss_gap_theory": 0.0, "max_residual": max_diff, "full_gradient_norm": grad_norm,
    }


def main(argv=None):
    from sgd_experiments.vote_runner import standalone

    return standalone("F", argv)


if __name__ == "__main__":
    main()
