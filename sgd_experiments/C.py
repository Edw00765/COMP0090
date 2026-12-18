"""
# Experiments C1 and C2: The role of the prediction Jacobian in gradient noise.
# C1 moves the same number of conflicting label pairs between the centre
# and edges of the Runge input grid while keeping the risk function unchanged.
# C2 uses a single ReLU unit to show that gradient noise can vanish
# even with conflicting labels when the unit is inactive.
"""
import argparse
import csv
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sgd_experiments.B import DEFAULT_CONFIG
from sgd_experiments.core_model import (
    estimate_noise,
    half_squared_loss,
    load_checkpoint,
    per_example_gradients,
    prediction_jacobian,
    shared_minimum_datasets,
)

SAMPLING_SEED_OFFSET = 4_000_000


def location_masks(x: torch.Tensor) -> dict[str, torch.Tensor]:
    if x.shape != (129, 1) or not torch.allclose(x, -x.flip(0)):
        raise ValueError("C uses a symmetric grid with 129 points, as in proposal v3.")

    zero_idx = len(x) // 2
    near_zero = torch.zeros(len(x), dtype=torch.bool)
    near_zero[zero_idx - 16:zero_idx] = True
    near_zero[zero_idx + 1:zero_idx + 17] = True

    outer_pts = torch.zeros_like(near_zero)
    outer_pts[:16] = True
    outer_pts[-16:] = True
    return {"centre": near_zero, "edge": outer_pts}


def measure_seed(model, x, masks, seed, config):
    offset = config["delta"]
    label_sets = shared_minimum_datasets(model, x, offset)
    x_twice, clean_y = label_sets["exact_fit"]
    _, split_y = label_sets["active_conflict"]

    jac_rows = prediction_jacobian(model, x)
    jac_sq = jac_rows.square().sum(dim=1)
    batch_seed = SAMPLING_SEED_OFFSET + seed
    min_loss = 32 * offset**2 / (2 * len(x))
    seed_results = []

    for region, chosen in masks.items():
        split_rows = chosen.repeat_interleave(2).reshape(-1, 1)
        train_y = torch.where(split_rows, split_y, clean_y)
        if train_y.shape != (2 * len(x), 1) or (train_y != clean_y).sum().item() != 64:
            raise ValueError("Each condition must change exactly 64 of the 258 labels.")
        with torch.no_grad():
            avg_loss = half_squared_loss(model(x_twice), train_y).item()

        jac_total = jac_sq[chosen].sum().item()
        one_draw_var = offset**2 * jac_total / len(x)
        point_grads = per_example_gradients(model, x_twice, train_y)
        grad_size = point_grads.mean(dim=0).norm().item()
        if not math.isclose(avg_loss, min_loss, rel_tol=1e-11, abs_tol=1e-15):
            raise ValueError(f"Unexpected minimum loss for {region}, seed {seed}.")
        if not math.isfinite(grad_size) or grad_size > 1e-10:
            raise ValueError(f"Full gradient is too large for {region}, seed {seed}.")

        batches = estimate_noise(
            gradients=point_grads,
            minibatch_sizes=config["minibatch_sizes"],
            num_minibatch=config["num_minibatch"],
            seed=batch_seed,
            chunk_size=config["chunk_size"],
        )
        for batch in batches:
            m = batch["minibatch_size"]
            from_jac = one_draw_var / m
            from_cov = batch["predicted_noise"]
            if not math.isclose(from_jac, from_cov, rel_tol=1e-10, abs_tol=1e-15):
                raise ValueError(f"Jacobian check failed for {region}, seed {seed}, m={m}.")
            rel_err = abs(batch["measured_noise"] - from_jac) / from_jac
            seed_results.append({
                "task": "C",
                "condition": region,
                "seed": seed,
                "sampling_seed": batch_seed,
                "step": config["steps"],
                "n_points": len(x),
                "n_conflict_pairs": chosen.sum().item(),
                "delta": offset,
                "loss": avg_loss,
                "full_gradient_norm": grad_size,
                "minibatch_size": m,
                "num_minibatch": batch["num_minibatch"],
                "jacobian_sum": jac_total,
                "measured_noise": batch["measured_noise"],
                "predicted_noise": from_jac,
                "covariance_noise": from_cov,
                "mc_standard_error": batch["mc_standard_error"],
                "relative_error": rel_err,
            })
    return seed_results, jac_sq


def load_reference(ab_dir, seed, config):
    model_file = ab_dir / "checkpoints" / f"seed_{seed}" / "theta_star.pt"
    if not model_file.is_file():
        raise FileNotFoundError(f"Missing {model_file}. Run Experiment B first or check --ab-dir.")
    saved_info = torch.load(model_file, map_location="meta", weights_only=True)
    if saved_info["seed"] != seed or saved_info["step"] != config["steps"]:
        raise ValueError(f"Training seed or step mismatch in {model_file}.")
    if tuple(saved_info["hidden_widths"]) != tuple(config["hidden_widths"]):
        raise ValueError(f"Network width mismatch in {model_file}.")
    return load_checkpoint(model_file)


def collect_measurements(config, ab_dir):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runge_x = torch.linspace(
        config["x_min"], config["x_max"], config["n_points"], dtype=torch.float64
    ).reshape(-1, 1)
    regions = location_masks(runge_x)
    all_rows, jac_by_seed = [], []
    for fit_seed in config["seeds"]:
        print(f"[C1] Measuring seed {fit_seed}...", flush=True)
        fitted_net = load_reference(ab_dir, fit_seed, config)
        fit_rows, jac_sq = measure_seed(fitted_net, runge_x, regions, fit_seed, config)
        all_rows.extend(fit_rows)
        jac_by_seed.append(jac_sq)
        print(f"Training seed {fit_seed} completed with {len(fit_rows)} measurements.")

    c1_data = pd.DataFrame(all_rows)
    row_count = len(config["seeds"]) * len(regions) * len(config["minibatch_sizes"])
    duplicates = c1_data.duplicated(["seed", "condition", "minibatch_size"])
    if len(c1_data) != row_count or duplicates.any():
        raise ValueError("Incomplete or duplicate measurements.")
    return c1_data, runge_x, regions, torch.stack(jac_by_seed)


def condition_summary(frame):
    fields = [
        "loss", "full_gradient_norm", "measured_noise", "predicted_noise",
        "covariance_noise", "mc_standard_error", "relative_error",
    ]
    runs = frame.groupby(["task", "condition", "step", "minibatch_size"])
    averages = runs[fields].agg(["mean", "std"])
    averages.columns = [f"{field}_{agg}" for field, agg in averages.columns]
    averages.insert(0, "n_seeds", runs["seed"].nunique())
    return averages.reset_index()


def paired_comparisons(frame):
    pair_keys = ["seed", "sampling_seed", "minibatch_size"]
    noise_cols = ["measured_noise", "predicted_noise"]
    matched = frame.pivot(index=pair_keys, columns="condition", values=noise_cols)
    if matched.isna().any().any() or set(matched.columns.levels[1]) != {"centre", "edge"}:
        raise ValueError("Each seed and batch size must have both conditions.")

    contrasts = pd.DataFrame(index=matched.index)
    for kind in ("measured", "predicted"):
        inner_noise = matched[(f"{kind}_noise", "centre")]
        outer_noise = matched[(f"{kind}_noise", "edge")]
        contrasts[f"{kind}_centre"] = inner_noise
        contrasts[f"{kind}_edge"] = outer_noise
        contrasts[f"{kind}_gap"] = outer_noise - inner_noise
        contrasts[f"{kind}_ratio"] = outer_noise / inner_noise.where(inner_noise > 0)

    contrasts = contrasts.reset_index()
    by_batch = contrasts.groupby("minibatch_size")
    gap_stats = by_batch["seed"].nunique().to_frame("n_seeds")
    for kind in ("measured", "predicted"):
        for metric in ("gap", "ratio"):
            field = f"{kind}_{metric}"
            gap_stats[f"{field}_mean"] = by_batch[field].mean()
            gap_stats[f"{field}_std"] = by_batch[field].std()
        gap_stats[f"{kind}_ratio_count"] = by_batch[f"{kind}_ratio"].count()
        inner_mean = by_batch[f"{kind}_centre"].mean()
        gap_stats[f"{kind}_ratio_of_means"] = (
            by_batch[f"{kind}_edge"].mean() / inner_mean.where(inner_mean > 0)
        )
    return contrasts, gap_stats.reset_index()


def loglog_fits(summary):
    lines_out = []
    for region, region_data in summary.groupby("condition"):
        for source in ("measured", "predicted"):
            mean_noise = region_data[f"{source}_noise_mean"]
            positive = mean_noise > 0
            power, log_intercept = np.nan, np.nan
            if positive.sum() >= 2:
                power, log_intercept = np.polyfit(
                    np.log10(region_data.loc[positive, "minibatch_size"]), np.log10(mean_noise[positive]), 1
                )
            lines_out.append({
                "condition": region, "source": source, "n_sizes": int(positive.sum()),
                "slope": power, "intercept_log10": log_intercept,
            })
    return pd.DataFrame(lines_out)


def checkpoint_names(config):
    for saved_step in range(0, config["steps"], config["checkpoint_every"]):
        yield saved_step, f"step_{saved_step:06d}.pt"
    yield config["steps"], "theta_star.pt"


def validate_checkpoints(ab_dir, config):
    for seed in config["seeds"]:
        seed_folder = Path("checkpoints") / f"seed_{seed}"
        for step, ckpt_name in checkpoint_names(config):
            ckpt_file = Path(ab_dir) / seed_folder / ckpt_name
            if not ckpt_file.is_file():
                raise FileNotFoundError(
                    f"Missing checkpoint: {ckpt_file}. Choose a complete A/B run with --ab-dir."
                )
            info = torch.load(ckpt_file, map_location="meta", weights_only=True)
            if (info["step"] != step or info["seed"] != seed or
                tuple(info["hidden_widths"]) != tuple(config["hidden_widths"])):
                raise ValueError(f"Checkpoint metadata mismatch: {ckpt_file}")


def complete_ab_run(folder, config):
    b_summary = folder / "summary.csv"
    if not b_summary.is_file():
        return False
    with b_summary.open(newline="", encoding="utf-8-sig") as csv_file:
        if not any(row.get("task") == "B" for row in csv.DictReader(csv_file)):
            return False
    for seed in config["seeds"]:
        seed_dir = folder / "checkpoints" / f"seed_{seed}"
        for _, checkpoint in checkpoint_names(config):
            if not (seed_dir / checkpoint).is_file():
                return False
    return True


def sample_relu_noise(grads, avg_grad, m, seed_id, n_batches):
    draw_seed = 6_000_000 + 100 * seed_id + m
    rng = torch.Generator().manual_seed(draw_seed)
    batch_ids = torch.randint(len(grads), (n_batches, m), generator=rng)
    batch_grads = grads[batch_ids].mean(1)
    noise_sq = (batch_grads - avg_grad).square().sum(1)
    return draw_seed, noise_sq.mean().item(), noise_sq.std().item() / math.sqrt(n_batches)


def collect_c2(config):
    torch.set_num_threads(1)

    gap = config["delta"]
    n_batches = config["num_minibatch"]
    pair_x = torch.tensor([0., 0., 2., 2.], dtype=torch.float64)
    theta = torch.tensor([1., 1., -1.], dtype=pair_x.dtype, requires_grad=True)

    def relu_fit(weights):
        scale, slope, bias = weights
        return scale * torch.relu(slope * pair_x + bias)

    jac = torch.autograd.functional.jacobian(relu_fit, theta)
    check_jac = pair_x.new_tensor([[0., 0., 0.], [0., 0., 0.], [1., 2., 1.], [1., 2., 1.]])
    torch.testing.assert_close(jac, check_jac, atol=0, rtol=0)

    pair_targets = {
        "inactive": [-gap, gap, 1., 1.],
        "active": [0., 0., 1. - gap, 1. + gap],
    }
    by_point, by_draw, by_size = [], [], []

    for gate, labels in pair_targets.items():
        pair_y = pair_x.new_tensor(labels)
        fit_y = relu_fit(theta)
        pair_means = pair_y.view(2, 2).mean(1)
        torch.testing.assert_close(fit_y.detach().view(2, 2).mean(1), pair_means, rtol=0, atol=1e-15)

        point_loss = 0.5 * (fit_y - pair_y).square()
        grad_rows = []
        for value in point_loss:
            grad_rows.append(torch.autograd.grad(value, theta, retain_graph=True)[0])
        grads = torch.stack(grad_rows)
        avg_grad = grads.mean(0)
        grad_norm = avg_grad.norm().item()
        min_loss = point_loss.mean().item()

        if not math.isclose(min_loss, gap**2 / 4, abs_tol=1e-15) or grad_norm > 1e-14:
            raise ValueError("C2 minimum check failed.")
        if gate == "inactive" and torch.count_nonzero(grads).item():
            raise ValueError("C2 requires every inactive-conflict gradient to vanish.")

        for i in range(len(pair_x)):
            by_point.append({
                "condition": gate, "record": i,
                "x": pair_x[i].item(), "y": pair_y[i].item(), "prediction": fit_y[i].item(),
                "J_a": jac[i, 0].item(), "J_w": jac[i, 1].item(), "J_b": jac[i, 2].item(),
                "g_a": grads[i, 0].item(), "g_w": grads[i, 1].item(), "g_b": grads[i, 2].item(),
                "norm": grads[i].norm().item(),
            })

        single_var = (grads - avg_grad).square().sum(1).mean().item()
        for m in config["minibatch_sizes"]:
            formula = 0. if gate == "inactive" else 3 * gap**2 / m
            batch_var = single_var / m
            if not math.isclose(batch_var, formula, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError("C2 covariance and Jacobian predictions disagree.")

            trials = []
            for seed_id in config["seeds"]:
                draw_seed, noise, se = sample_relu_noise(grads, avg_grad, m, seed_id, n_batches)
                trials.append(noise)
                by_draw.append({
                    "condition": gate, "seed": seed_id, "sampling_seed": draw_seed,
                    "minibatch_size": m, "draws": n_batches, "loss": min_loss,
                    "full_gradient_norm": grad_norm, "measured_noise": noise,
                    "predicted_noise": formula, "mc_se": se,
                })

            by_size.append({
                "condition": gate, "minibatch_size": m, "loss": min_loss,
                "full_gradient_norm": grad_norm, "n_seeds": len(trials),
                "measured_noise_mean": statistics.mean(trials),
                "measured_noise_std": statistics.stdev(trials) if len(trials) > 1 else np.nan,
                "predicted_noise_mean": formula, "population_noise": batch_var,
            })

    return {
        "c2_records": pd.DataFrame(by_point),
        "c2_per_seed": pd.DataFrame(by_draw),
        "c2_summary": pd.DataFrame(by_size),
    }


def plot_c2_results(path, summary):
    from sgd_experiments import plotting

    return plotting.plot_c2_results(path, summary)


def export_results(output_dir, config, tables, x, masks, sensitivities, make_plots=True,
                   *, ab_dir, save_config=False):
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists. Choose a new output folder.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as scratch:
        run_folder = Path(scratch) / "run"
        run_folder.mkdir()
        if "c2_summary" in tables:
            (run_folder / "C2").mkdir()
        for name, table in tables.items():
            if name.startswith("c2_"):
                csv_path = run_folder / "C2" / f"{name[3:]}.csv"
            else:
                csv_path = run_folder / f"{name}.csv"
            table.to_csv(csv_path, index=False)

        shared_cols = ["condition", "minibatch_size", "n_seeds", "loss", "full_gradient_norm",
                       "measured_noise_mean", "measured_noise_std", "predicted_noise_mean"]
        parts = []
        for key, part in (("summary", "C1"), ("c2_summary", "C2")):
            if key in tables:
                section = tables[key].rename(columns={"loss_mean": "loss",
                                                    "full_gradient_norm_mean": "full_gradient_norm"})
                section = section[shared_cols].copy()
                section.insert(0, "part", part)
                parts.append(section)
        pd.concat(parts, ignore_index=True).to_csv(run_folder / "experiment_c_summary.csv", index=False)

        if save_config:
            saved_config = dict(config, sampling_seed_offset=SAMPLING_SEED_OFFSET)
            saved_config["parts"] = [section["part"].iloc[0] for section in parts]
            if "summary" in tables:
                saved_config["ab_run"] = ab_dir.name
            if "c2_summary" in tables:
                saved_config["C2"] = {"parameters": [1, 1, -1], "output_bias": "fixed zero",
                                      "inputs": [0, 0, 2, 2], "seed_formula": "6000000 + 100*seed + m"}
            (run_folder / "config.json").write_text(json.dumps(saved_config, indent=2), encoding="utf-8")

        if make_plots and "summary" in tables:
            from sgd_experiments.plotting import plot_c_results

            plot_c_results(run_folder, x, masks, sensitivities, tables["summary"])
        if make_plots and "c2_summary" in tables:
            plot_c2_results(run_folder / "C2" / "task_c2_noise.pdf", tables["c2_summary"])
        run_folder.rename(output_dir)


def run(config: dict, ab_dir: Path | None, output_dir: Path, make_plots: bool = True,
        *, save_config: bool = False, part: str = "both") -> list[dict]:
    if part not in {"both", "C1", "C2"}:
        raise ValueError("Choose both, C1 or C2.")
    if Path(output_dir).exists():
        raise FileExistsError(f"{output_dir} already exists. Choose a new --output-dir.")
    results = {}
    grid_x = regions = jac_sq = None

    if part in ("C1", "both"):
        ab_dir = Path(ab_dir) if ab_dir else latest_ab_dir(config)
        validate_checkpoints(ab_dir, config)
        c1_rows, grid_x, regions, jac_sq = collect_measurements(config, ab_dir)
        c1_summary = condition_summary(c1_rows)
        pairs, pair_stats = paired_comparisons(c1_rows)
        results.update(per_seed=c1_rows, summary=c1_summary, paired_by_seed=pairs,
                       paired_summary=pair_stats, loglog_fits=loglog_fits(c1_summary))

    if part in ("C2", "both"):
        results.update(collect_c2(config))

    export_results(output_dir, config, results, grid_x, regions, jac_sq, make_plots,
                   ab_dir=ab_dir, save_config=save_config)
    if part == "C2":
        return results["c2_summary"].to_dict("records")
    return results["summary"].to_dict("records")


def latest_ab_dir(config, results_dir=None):
    root = Path(results_dir) if results_dir is not None else Path("results")
    folders = [root / "ab", *root.glob("b_run_*")]
    finished = [folder for folder in folders if complete_ab_run(folder, config)]
    if not finished:
        raise FileNotFoundError(
            f"No completed A/B run found in {root}. Run B.py to completion first "
            "or use --ab-dir to select a directory with all step and final checkpoints."
        )
    return max(finished, key=lambda folder: (folder / "summary.csv").stat().st_mtime_ns)


def main():
    cli = argparse.ArgumentParser(
        description=(
            "Experiment C. How does the prediction Jacobian affect minibatch noise?\n\n"
            "C1 moves 32 conflicting pairs between the centre and edges of the Runge grid.\n"
            "C2 moves a single conflicting pair across a ReLU gate.\n"
            "Run both by default or select --part C1 or --part C2. Only C1 uses B.\n"
        )
    )
    cli.add_argument("--part", choices=["both", "C1", "C2"], default="both",
                     help="Run both parts by default. C2 runs without A/B checkpoints.")
    cli.add_argument("--ab-dir", type=Path,
                     help="A/B directory containing checkpoints/ (default: latest complete project run).")
    cli.add_argument("--output-dir", type=Path,
                     help="A new directory. By default, use results/c_run_<timestamp>.")
    cli.add_argument("--no-plots", action="store_true",
                     help="Save the CSV tables without figures.")
    cli.add_argument("--save-config", action="store_true",
                     help="Optionally write config.json alongside the results.")
    options = cli.parse_args()
    save_to = options.output_dir
    if save_to is None:
        save_to = Path("results") / f"c_run_{datetime.now():%Y%m%d_%H%M%S_%f}"
    try:
        run(DEFAULT_CONFIG, options.ab_dir, save_to, make_plots=not options.no_plots,
            save_config=options.save_config, part=options.part)
    except (OSError, ValueError) as problem:
        cli.error(str(problem))
    for result in pd.read_csv(save_to / "experiment_c_summary.csv").itertuples():
        print(f"[{result.part}] {result.condition:8s} m={result.minibatch_size:2d} | "
              f"measured={result.measured_noise_mean:.6g} | SD={result.measured_noise_std:.4g} | "
              f"Jacobian={result.predicted_noise_mean:.6g}")
    print(f"C results saved in {save_to.resolve()}")


if __name__ == "__main__":
    main()
