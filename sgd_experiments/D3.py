"""
Experiment D3: The effect of the trainable parameter set on gradient noise.
Using the exact-fit checkpoints from D2, we compare gradient noise
for the readout alone and for the entire ReLU head.
This isolates the contribution of the hidden-layer gradients while
keeping the model predictions and minimum loss unchanged.
"""
import csv
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


SIZES = (1, 4, 16, 64)


def _grams(state):
    features = np.asarray(state["X"], dtype=np.float64)
    hidden_weights = np.asarray(state["W"], dtype=np.float64)
    design = np.asarray(state["Z"], dtype=np.float64)
    readout = np.asarray(state["theta"], dtype=np.float64).reshape(-1)

    pre_relu = features @ hidden_weights
    expected_shape = (len(features), hidden_weights.shape[1] + 1)
    if (
        design.shape != expected_shape
        or not np.allclose(design[:, :-1], pre_relu.clip(min=0), rtol=1e-10, atol=1e-12)
        or not np.array_equal(design[:, -1], np.ones(len(features)))
    ):
        raise ValueError("D3 requires Z = [ReLU(X @ W), 1] from the same checkpoint.")

    gate_grad = (pre_relu > 0) * readout[:-1]
    readout_gram = design @ design.T
    hidden_gram = (features @ features.T) * (gate_grad @ gate_grad.T)
    return design @ readout, readout_gram, hidden_gram


def _paired_mc(K, weights, residual, indices, vote_offsets):
    full_coeff = weights * residual
    projected = K @ full_coeff
    full_norm_sq = full_coeff @ projected
    n_draws, batch_size = indices.shape
    noise = np.empty((2, n_draws))

    for start in range(0, n_draws, 128):
        chunk = slice(start, start + 128)
        image_ids = indices[chunk]
        batch_gram = K[image_ids[:, :, None], image_ids[:, None, :]]
        batch_projection = projected[image_ids]
        mean_error = residual[image_ids]
        vote_error = mean_error + vote_offsets[chunk]

        for result, error in zip(noise, (vote_error, mean_error)):
            coeff = error / batch_size
            batch_norm_sq = np.einsum("bi,bij,bj->b", coeff, batch_gram, coeff)
            cross_term = (coeff * batch_projection).sum(axis=1)
            result[chunk] = np.maximum(0, batch_norm_sq - 2 * cross_term + full_norm_sq)
    return noise


def _measure(state, draws):
    fit_seed = int(state["seed"])
    image_weights = np.asarray(state["weights"], dtype=np.float64).reshape(-1)
    cat_share = np.asarray(state["p"], dtype=np.float64).reshape(-1)
    predictions, readout_gram, hidden_gram = _grams(state)
    errors = predictions - cat_share

    if (
        not np.isfinite(errors).all()
        or np.max(np.abs(errors)) > 1e-8
        or np.any((cat_share < 0) | (cat_share > 1))
    ):
        raise ValueError("D3 requires an exact D fit to the binary vote proportions.")
    if np.any(image_weights <= 0) or not np.isclose(image_weights.sum(), 1, rtol=0, atol=1e-10):
        raise ValueError("D3 requires positive normalised vote weights.")

    vote_var = image_weights * cat_share * (1 - cat_share)
    for m in SIZES:
        rng = np.random.default_rng([fit_seed, 3003, m])
        sampled_ids = rng.choice(len(cat_share), size=(draws, m), p=image_weights)
        batch_share = cat_share[sampled_ids]
        cat_votes = rng.random(sampled_ids.shape) < batch_share
        vote_shift = batch_share - cat_votes

        result = {"seed": fit_seed, "minibatch_size": m, "draws": draws}
        readout_noise = _paired_mc(readout_gram, image_weights, errors, sampled_ids, vote_shift)
        hidden_noise = _paired_mc(hidden_gram, image_weights, errors, sampled_ids, vote_shift)
        readout_sq = np.diag(readout_gram)
        hidden_sq = np.diag(hidden_gram)

        scopes = [
            ("readout", readout_noise, readout_sq),
            ("full", readout_noise + hidden_noise, readout_sq + hidden_sq),
            ("increase", hidden_noise, hidden_sq),
        ]
        for scope, noise, jac_sq in scopes:
            by_vote, by_image = noise
            noise_diff = by_vote - by_image
            result[f"{scope}_vote_noise"] = by_vote.mean()
            result[f"{scope}_mean_noise"] = by_image.mean()
            result[f"{scope}_gap"] = noise_diff.mean()
            result[f"{scope}_predicted_gap"] = vote_var @ jac_sq / m
            result[f"{scope}_mc_se"] = noise_diff.std(ddof=1) / np.sqrt(draws)
        yield result


def _write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        csv_out = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        csv_out.writeheader()
        csv_out.writerows(rows)


def _plot(summary, path, synthetic):
    if __package__:
        from . import plotting
    else:
        import plotting

    return plotting.plot_d3_results(summary, path, synthetic)


def run(states, output_dir, *, draws=2000, plots=True, synthetic=False):
    if draws < 2:
        raise ValueError("D3 needs at least two minibatch draws.")

    seed_rows = []
    for checkpoint in states:
        if checkpoint["regime"] == "exact":
            seed_rows.extend(_measure(checkpoint, draws))
    if not seed_rows:
        raise ValueError("D3 needs at least one exact D checkpoint.")

    by_size = []
    for m in SIZES:
        batch_rows = [row for row in seed_rows if row["minibatch_size"] == m]
        averages = {"minibatch_size": m, "n_seeds": len(batch_rows), "draws": draws}
        for field in seed_rows[0]:
            if field in ("seed", "minibatch_size", "draws"):
                continue
            across_seeds = [row[field] for row in batch_rows]
            averages[f"{field}_mean"] = np.mean(across_seeds)
            averages[f"{field}_std"] = np.std(across_seeds, ddof=1) if len(across_seeds) > 1 else float("nan")
        by_size.append(averages)

    save_dir = Path(output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    _write(save_dir / "per_seed.csv", seed_rows)
    _write(save_dir / "summary.csv", by_size)
    if plots:
        _plot(by_size, save_dir / "parameter_scope.pdf", synthetic)
    return seed_rows


def main(argv=None):
    from sgd_experiments.vote_runner import standalone

    return standalone("D3", argv)


if __name__ == "__main__":
    main()
