"""
Experiment D2: Gradient noise under exact and imperfect fits.
We fit wide and narrow linear readouts on fixed random ReLU features
using weighted least squares on CIFAR-10H vote proportions.
Comparing individual votes with mean labels separates the noise due
to fitting residuals from the additional noise due to human disagreement.
"""
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sgd_experiments.linear_solution import solve

CAT = 3


def load_cache(path=None):
    cache = None
    if path is None:
        path = Path(__file__).resolve().parent / "data" / "cifar10h_resnet18_features.pt"
        if not path.is_file():
            print("Building the original D cache (requires PyTorch, torchvision and network).", flush=True)
            from sgd_experiments.D import load_features

            cache = load_features()
    else:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)

    if cache is None:
        suffix = path.suffix.lower()
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as saved:
                keys = ("features", "counts", "labels", "ids")
                cache = {name: saved[name] for name in keys if name in saved}
        elif suffix == ".pt":
            import torch

            cache = torch.load(path, map_location="cpu", weights_only=True)
        else:
            raise ValueError("Use a .pt or .npz file containing features and counts.")

    features = np.asarray(cache["features"], dtype=np.float64)
    votes = np.asarray(cache["counts"])
    n_images = len(features)
    image_ids = np.asarray(cache.get("ids", np.arange(n_images)))

    features_ok = features.ndim == 2 and features.shape[1] > 0 and np.isfinite(features).all()
    counts_ok = (
        votes.shape == (n_images, 10) and np.isfinite(votes).all()
        and (votes >= 0).all() and (votes == np.floor(votes)).all()
        and (votes.sum(axis=1) > 0).all()
    )
    ids_ok = (
        image_ids.shape == (n_images,) and np.issubdtype(image_ids.dtype, np.integer)
        and len(np.unique(image_ids)) == n_images
    )
    if not (features_ok and counts_ok and ids_ok):
        raise ValueError("Need finite (N,d) features, integer (N,10) counts, positive totals and unique IDs.")

    if "labels" in cache:
        classes = np.asarray(cache["labels"]).reshape(-1)
        if len(classes) != n_images or (n_images == 10000 and np.mean(votes.argmax(1) == classes) < 0.90):
            raise ValueError("Check agreement and row order of the CIFAR labels and votes.")
    return features, votes.astype(np.int64), image_ids.astype(np.int64), str(path.resolve())


def synthetic(n):
    rng = np.random.default_rng(71003)
    pool_size = max(100, 3 * n)
    demo_x = rng.normal(size=(pool_size, 512)).clip(min=0)
    totals = rng.integers(45, 57, size=pool_size)
    fractions = np.resize([0, 1, .08, .29, .51, .71, .95], pool_size)
    cat_votes = np.rint(totals * fractions).astype(int)
    demo_votes = np.zeros((pool_size, 10), dtype=np.int64)
    demo_votes[:, CAT] = cat_votes
    other_classes = [label for label in range(10) if label != CAT]

    for i in range(pool_size):
        first, second = rng.choice(other_classes, 2, replace=False)
        remaining = totals[i] - cat_votes[i]
        second_count = 0 if i % 2 else rng.binomial(remaining, .25)
        demo_votes[i, second] = second_count
        demo_votes[i, first] = remaining - second_count
    return demo_x, demo_votes, np.arange(pool_size), "SYNTHETIC"


def choose(counts, n, selection_seed=0):
    cat_share = counts[:, CAT] / counts.sum(axis=1)
    if n < 6 or n > len(cat_share):
        raise ValueError(f"Choose at least 6 and at most {len(cat_share)} images.")

    mixed = (cat_share > 0) & (cat_share < 1)
    if n == len(cat_share):
        if not mixed.any() or mixed.all():
            raise ValueError("Include both disputed and unanimous images.")
        return np.arange(n)

    rng = np.random.default_rng(selection_seed)
    n_mixed = round(n * .5)
    per_bin, extra = divmod(n_mixed, 5)
    edges = np.linspace(0., 1., 6)
    picked = []
    leftovers = []
    for i in range(5):
        in_bin = (cat_share >= edges[i]) & (cat_share < edges[i + 1])
        pool = rng.permutation(np.flatnonzero(mixed & in_bin))
        take = per_bin + int(i < extra)
        picked.append(pool[:take])
        leftovers.append(pool[take:])

    shortfall = n_mixed - sum(len(group) for group in picked)
    if shortfall:
        spare_ids = rng.permutation(np.concatenate(leftovers))
        picked.append(spare_ids[:shortfall])

    n_unanimous = n - sum(len(group) for group in picked)
    all_cat = np.flatnonzero(cat_share == 1)
    no_cat = np.flatnonzero(cat_share == 0)
    n_cat = min(n_unanimous // 2, len(all_cat))
    n_other = min(n_unanimous - n_cat, len(no_cat))
    n_cat = n_unanimous - n_other
    if n_unanimous == n or n_cat > len(all_cat):
        raise ValueError("Cannot select both vote types at this N. Reduce --n-images.")

    picked.append(rng.choice(all_cat, n_cat, replace=False))
    picked.append(rng.choice(no_cat, n_other, replace=False))
    return np.sort(np.concatenate(picked))


def normalise(features):
    mean_x = features.mean(axis=0)
    centred = features - mean_x
    row_norms = np.linalg.norm(centred, axis=1)
    if row_norms.min() <= 1e-14:
        raise ValueError("A centred feature is zero. Inspect the feature cache.")
    unit_x = centred / row_norms[:, None]
    return np.column_stack([unit_x, np.ones(len(centred))]), mean_x


def design(X, hidden_width, seed):
    rng = np.random.default_rng(90100 + seed)
    hidden_weights = rng.standard_normal((hidden_width, X.shape[1])).T * np.sqrt(2. / hidden_width)
    hidden_weights[-1] = 0.
    relu_x = np.maximum(X @ hidden_weights, 0.)
    readout_x = np.column_stack([relu_x, np.ones(len(X))])
    return readout_x, hidden_weights


def prepare(Z, counts, ids, *, regime):
    votes_per_image = counts.sum(axis=1)
    cat_votes = counts[:, CAT]
    cat_share = cat_votes / votes_per_image
    image_weights = votes_per_image / votes_per_image.sum()
    root_weights = np.sqrt(image_weights)

    readout, rank, singular_vals = solve(Z * root_weights[:, None], cat_share * root_weights)
    fitted = Z @ readout
    residual = fitted - cat_share
    grad_norm = float(np.linalg.norm(Z.T @ (image_weights * residual)))
    worst_error = float(np.abs(residual).max())

    if grad_norm > 1e-8 or not np.isfinite(worst_error + grad_norm):
        raise ArithmeticError("Weighted least squares failed its stationarity check.")
    if regime == "exact" and (rank < len(cat_share) or worst_error > 1e-8):
        raise ArithmeticError(
            f"Exact design rank {rank}/{len(cat_share)}, max residual {worst_error:g}. "
            "Increase --width or check for duplicate features."
        )
    if regime == "imperfect" and worst_error <= 1e-8:
        raise ArithmeticError("Small model also interpolated. Reduce --narrow-width.")

    cat_error = cat_votes @ (1 - fitted)**2
    other_error = (votes_per_image - cat_votes) @ fitted**2
    vote_loss = .5 * ((cat_error + other_error) / votes_per_image.sum())
    mean_loss = .5 * (image_weights @ residual**2)
    loss_gap = .5 * (image_weights @ (cat_share * (1. - cat_share)))

    return {
        "Z": Z, "counts": counts, "ids": ids, "theta": readout,
        "weights": image_weights, "p": cat_share,
        "prediction": fitted[:, None], "targets": cat_share[:, None],
        "vote_scale": 1., "smoothing": 0., "rank": int(rank),
        "smallest_singular_value": float(singular_vals[-1]),
        "loss_mean": float(mean_loss), "loss_vote": float(vote_loss),
        "loss_gap_theory": float(loss_gap), "full_gradient_norm": grad_norm,
        "max_residual": worst_error, "regime": regime,
    }


def main(argv=None):
    from sgd_experiments.vote_runner import standalone

    return standalone("D2", argv)


if __name__ == "__main__":
    main()
