"""
Experiment E: The effect of learning rate decay on SGD at a minimum.
Starting from the exact and imperfect least-squares solutions in D2,
we run readout-only SGD with constant and linearly decaying learning rates.
We compare excess training loss under mean labels and individual votes
to examine how gradient noise affects SGD near a minimum.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


_LABELS = ("mean_labels", "individual_votes")
_SCHEDULES = ("constant", "linear_decay")
_FLOOR = 0.01


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        table = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def _check(state):
    features = np.asarray(state["Z"], dtype=np.float64)
    cat_prob = np.asarray(state["p"], dtype=np.float64)
    weights = np.asarray(state["weights"], dtype=np.float64)
    readout = np.asarray(state["theta"], dtype=np.float64)
    if (features.ndim != 2 or not features.size or cat_prob.shape != (len(features),)
            or weights.shape != cat_prob.shape or readout.shape != (features.shape[1],)):
        raise ValueError("E expects Z[n,d], p[n], weights[n], theta[d].")
    if not all(np.isfinite(arr).all() for arr in (features, cat_prob, weights, readout)):
        raise ValueError("Non-finite D state in E.")
    if (np.any((cat_prob < 0) | (cat_prob > 1)) or np.any(weights <= 0)
            or abs(weights.sum() - 1.0) > 1e-10):
        raise ValueError("Invalid probabilities or vote weights in E.")

    weights = weights / weights.sum()
    residuals = features @ readout - cat_prob
    grad_sq = np.sum((features.T @ (weights * residuals)) ** 2)
    row_sq = np.einsum("ij,ij->i", features, features)
    if row_sq.max() <= 0 or grad_sq > 1e-16 * max(1.0, row_sq.max()):
        raise ValueError("E needs a stationary weighted least-squares readout from D.")

    seed = int(state["seed"])
    regime = str(state["regime"])
    if seed < 0 or regime not in {"exact", "imperfect"}:
        raise ValueError("E expects a nonnegative seed and an exact or imperfect regime.")
    return dict(Z=features, p=cat_prob, w=weights, theta=readout, r=residuals,
                norm_sq=row_sq, grad_sq=grad_sq, seed=seed, regime=regime)


def _draw(state, count, m, *, pilot):
    draw_seed = np.random.SeedSequence([state["seed"], 8008, int(pilot)])
    rng = np.random.default_rng(draw_seed)
    image_ids = rng.choice(len(state["p"]), size=(count, m), replace=True, p=state["w"])
    cat_votes = rng.random(image_ids.shape) < state["p"][image_ids]
    return image_ids, cat_votes.astype(np.float64)


def _pilot(states, m, eta, pilot_steps):
    max_row_sq = float(max(fit["norm_sq"].max() for fit in states))
    if eta is None:
        trial_rates = [factor / max_row_sq for factor in (1.0, 0.5, 0.25)]
    else:
        trial_rates = [float(eta)]
    if not all(0 < rate < 2 / max_row_sq for rate in trial_rates):
        raise ValueError(f"E requires 0 < eta < {2/max_row_sq:.6g} for this design.")

    paired_rates = np.repeat(trial_rates, 2)
    worst_rms = np.zeros(len(trial_rates))
    for fit in states:
        image_ids, votes = _draw(fit, pilot_steps, m, pilot=True)
        features = fit["Z"]
        weight_change = np.zeros((features.shape[1], len(paired_rates)))
        for batch, vote in zip(image_ids, votes):
            batch_x = features[batch]
            errors = batch_x @ weight_change + fit["r"][batch, None]
            errors[:, 1::2] += (fit["p"][batch] - vote)[:, None]
            weight_change -= (batch_x.T @ errors) * (paired_rates / m)
            rms = np.sqrt(fit["w"] @ ((features @ weight_change) ** 2))
            worst_rms = np.maximum(worst_rms, rms.reshape(-1, 2).max(axis=1))

    stable = np.isfinite(worst_rms) & (worst_rms <= 1.0)
    if not stable.any():
        raise FloatingPointError("No stable E pilot rate. Try a smaller eta.")
    return dict(
        max_row_squared_norm=max_row_sq, candidates=trial_rates,
        peak_rms_displacement=[float(v) if np.isfinite(v) else None for v in worst_rms],
        accepted=stable.tolist(), eta0=max(np.array(trial_rates)[stable].tolist()),
        pilot_steps=pilot_steps, override=eta is not None,
        selection="Largest candidate below 2/L with peak weighted RMS shift <= 1 "
                  "across every state and both labels using constant rates.",
    )


def _rates(steps, tau, rate):
    step_rates = np.full((steps, 4), rate)
    fraction = np.minimum(np.arange(steps) / tau, 1)
    step_rates[:, 1::2] *= (1 - (1 - _FLOOR) * fraction)[:, None]
    step_rates[tau:, 1::2] = rate * _FLOOR
    return step_rates


def _losses(pred, cat_prob, weights):
    p = cat_prob[:, None]
    mean_loss = 0.5 * weights @ ((pred - p) ** 2)
    vote_loss = 0.5 * weights @ (p * (1 - pred) ** 2 + (1 - p) * pred ** 2)
    return np.stack([mean_loss, vote_loss])


def _paired_run(s, m, steps, tau, rate):
    features, cat_prob = s["Z"], s["p"]
    weights, readout, residuals = s["w"], s["theta"], s["r"]
    image_ids, votes = _draw(s, steps, m, pilot=False)
    n_images, width = features.shape
    weight_change = np.zeros((width, 4))
    pred_change = np.zeros((n_images, 4))
    excess_loss = np.zeros((steps + 1, 4))
    step_rates = _rates(steps, tau, rate)
    gram = features @ features.T if n_images <= 2048 and width > 2 * m else None

    for step, (batch, vote) in enumerate(zip(image_ids, votes)):
        batch_x = features[batch]
        errors = batch_x @ weight_change + residuals[batch, None]
        errors[:, 2:] += (cat_prob[batch] - vote)[:, None]
        scaled_errors = errors * (step_rates[step] / m)
        weight_change -= batch_x.T @ scaled_errors
        if step == 0:
            first_move_sq = np.sum(weight_change ** 2, axis=0)
            np.testing.assert_array_equal(weight_change[:, ::2], weight_change[:, 1::2])
        if gram is None or (step + 1) % 100 == 0:
            pred_change = features @ weight_change
        else:
            pred_change -= gram[batch].T @ scaled_errors
        excess_loss[step + 1] = 0.5 * (weights @ (pred_change ** 2))
    if not np.isfinite(excess_loss).all():
        raise FloatingPointError("Non-finite E trajectory.")

    final_pred = features @ (readout[:, None] + weight_change)
    start_pred = (features @ readout)[:, None]
    loss_gap = _losses(final_pred, cat_prob, weights) - _losses(start_pred, cat_prob, weights)
    max_error = float(np.max(np.abs(loss_gap - excess_loss[-1])))
    if not np.allclose(loss_gap, excess_loss[-1], atol=1e-10, rtol=1e-7):
        raise ArithmeticError("E excess disagrees with direct mean or vote losses.")

    estimates = []
    late_loss = excess_loss[tau + 1:].mean(axis=0)
    for pair, label in enumerate(_LABELS):
        const_loss, decay_loss = late_loss[2 * pair:2 * pair + 2]
        vote_var = cat_prob * (1 - cat_prob) if pair else 0.0
        mean_sq = residuals**2 + vote_var
        grad_var = float(weights @ (mean_sq * s["norm_sq"]) - s["grad_sq"])
        initial_noise = max(0.0, grad_var) / m
        estimates.append(dict(
            regime=s["regime"], seed=s["seed"], condition=label, n_images=n_images,
            n_parameters=width, batch_size=m, eta0=rate, eta_floor=_FLOOR * rate,
            steps=steps, tau=tau, window_start=tau + 1, window_end=steps,
            constant_excess=const_loss, decay_excess=decay_loss,
            change_decay_minus_constant=decay_loss - const_loss,
            initial_noise=initial_noise, initial_grad_norm=np.sqrt(s["grad_sq"]),
            first_update_sq=first_move_sq[2 * pair],
            expected_first_update_sq=rate**2 * (initial_noise + s["grad_sq"]),
            final_objective_check_max_error=max_error,
        ))
    return estimates, excess_loss, step_rates


def _plot(path, regime, mean, sd, tau, n_seeds, synthetic):
    if __package__:
        from . import plotting
    else:
        import plotting

    return plotting.plot_e_results(path, regime, mean, sd, tau, n_seeds, synthetic)


def _summary_rows(regime, per_fit, n_seeds):
    fields = ("constant_excess", "decay_excess", "change_decay_minus_constant",
              "initial_noise", "first_update_sq", "expected_first_update_sq")
    for label in _LABELS:
        matches = [row for row in per_fit if row["regime"] == regime and row["condition"] == label]
        summary = dict(regime=regime, condition=label, n_seeds=n_seeds)
        for field in fields:
            values = [row[field] for row in matches]
            summary[field + "_mean"] = np.mean(values)
            summary[field + "_std"] = np.std(values, ddof=1) if n_seeds > 1 else ""
        yield summary


def run(states, output_dir, *, quick=False, plots=True, batch_size=16,
        steps=None, tau=None, eta=None, synthetic=False):
    fits = [_check(state) for state in states]
    fit_ids = {(fit["regime"], fit["seed"]) for fit in fits}
    if not fits or len(fit_ids) != len(fits):
        raise ValueError("Pass one D state per unique (regime, seed).")
    n_steps = (180 if quick else 1500) if steps is None else int(steps)
    decay_end = 2 * n_steps // 3 if tau is None else int(tau)
    m = int(batch_size)
    if not 0 < decay_end < n_steps or m < 1:
        raise ValueError("E requires 0 < tau < steps and a positive batch size.")

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    pilot = _pilot(fits, m, eta, 12 if quick else 48)
    start_rate = pilot["eta0"]
    pilot.update(
        steps=n_steps, tau=decay_end, batch_size=m, decay_floor_fraction=_FLOOR,
        eta_floor=start_rate * _FLOOR, observation_window_inclusive=[decay_end + 1, n_steps],
        seed_scheme="NumPy default_rng(SeedSequence([seed,8008,pilot_flag]))",
        change_definition="mean excess with decay minus mean excess with constant eta",
        uncertainty="Across-seed sample SD, left blank for a single seed",
    )
    (folder / "pilot.json").write_text(json.dumps(pilot, indent=2), encoding="utf-8")

    per_fit, summaries = [], []
    with ((folder / "trajectories.csv").open("w", newline="", encoding="utf-8") as raw_file,
          (folder / "trajectory_summary.csv").open("w", newline="", encoding="utf-8") as avg_file):
        paths = csv.writer(raw_file)
        averages = csv.writer(avg_file)
        paths.writerow(["regime", "seed", "condition", "schedule", "step", "eta_used", "excess_loss"])
        averages.writerow(["regime", "condition", "schedule", "step", "n_seeds", "excess_mean", "excess_std"])

        for regime in sorted({fit["regime"] for fit in fits}):
            curves = []
            for fit in fits:
                if fit["regime"] != regime:
                    continue
                rows, losses, rates = _paired_run(fit, m, n_steps, decay_end, start_rate)
                per_fit.extend(rows)
                curves.append(losses)
                for col in range(4):
                    tags = [regime, fit["seed"], _LABELS[col // 2], _SCHEDULES[col % 2]]
                    for step, loss in enumerate(losses[:, col]):
                        used_rate = rates[step - 1, col] if step else ""
                        paths.writerow(tags + [step, used_rate, loss])

            n_seeds = len(curves)
            mean_curve = np.mean(curves, axis=0)
            spread = np.std(curves, axis=0, ddof=1) if n_seeds > 1 else np.zeros_like(mean_curve)
            for col in range(4):
                tags = [regime, _LABELS[col // 2], _SCHEDULES[col % 2]]
                for step, loss in enumerate(mean_curve[:, col]):
                    sd = spread[step, col] if n_seeds > 1 else ""
                    averages.writerow(tags + [step, n_seeds, loss, sd])

            summaries.extend(_summary_rows(regime, per_fit, n_seeds))
            if plots:
                _plot(folder / f"E_{regime}.pdf", regime, mean_curve, spread, decay_end, n_seeds, synthetic)

    _write(folder / "per_seed.csv", per_fit)
    _write(folder / "summary.csv", summaries)
    return per_fit


def main(argv=None):
    from sgd_experiments.vote_runner import standalone

    return standalone("E", argv)


if __name__ == "__main__":
    main()
