"""
Experiments A and B: Runge regression and gradient noise at a shared minimum.
A trains a ReLU network on the Runge function and measures minibatch
gradient noise at different training checkpoints.
B constructs exact-fit and conflicting-label datasets at each checkpoint
and compares gradient noise under independent and paired sampling.
"""
import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sgd_experiments.core_model import (
    RungeMLP,
    estimate_noise,
    half_squared_loss,
    per_example_gradients,
    runge,
    save_checkpoint,
    shared_minimum_datasets,
)

DEFAULT_CONFIG = {
    "seeds": (0, 1, 2, 3, 4),
    "n_points": 129,
    "x_min": -5.0,
    "x_max": 5.0,
    "hidden_widths": (32, 32),
    "steps": 3000,
    "learning_rate": 0.02,
    "train_batch_size": 16,
    "minibatch_sizes": (4, 16, 64),
    "num_minibatch": 1000,
    "chunk_size": 500,
    "checkpoint_every": 1000,
    "delta": 0.1,
}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# This function evaluates gradient noise at one fixed model
def measure(
    model: RungeMLP,
    x: torch.Tensor,
    y: torch.Tensor,
    config: dict,
    seed: int,
    step: int,
    task: str,
    condition: str,
    sampling_seed: int,
    paired: bool = False,
    compare_pairs: bool = False,
) -> list[dict]:
    # First, we calculate a loss gradient for every record in respect to all model parameters, which is stored in the variable gradients
    gradients = per_example_gradients(model, x, y)
    # Then, we calculate the norm of the average gradient across all records to get the full dataset gradient norm (essentially the gradient of the full dataset)
    full_gradient_norm = gradients.mean(dim=0).norm().item()
    with torch.no_grad():
        loss = half_squared_loss(model(x), y).item() # Then we calculate the full dataset loss here.
    # Only the row selection changes between the two conflict measurements.
    sizes = config["minibatch_sizes"]
    samplers = [(condition, sizes, paired)]
    if compare_pairs:
        even_sizes = tuple(size for size in sizes if size % 2 == 0)
        if even_sizes:
            samplers.append(("paired_active_conflict", even_sizes, True))
    rows = []
    for label, batch_sizes, use_pairs in samplers:
        for estimate in estimate_noise(
            gradients=gradients,
            minibatch_sizes=batch_sizes,
            num_minibatch=config["num_minibatch"],
            seed=sampling_seed,
            chunk_size=config["chunk_size"],
            paired=use_pairs,
        ):
            rows.append({
                "task": task,
                "condition": label,
                "seed": seed,
                "step": step,
                "loss": loss,
                "full_gradient_norm": full_gradient_norm,
                "minibatch_size": estimate["minibatch_size"],
                "measured_noise": estimate["measured_noise"],
                "predicted_noise": estimate["predicted_noise"],
            })
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (row["task"], row["condition"], row["step"], row["minibatch_size"])
        groups[key].append(row)
    summary = []
    metrics = (
        "loss", "full_gradient_norm", "measured_noise", "predicted_noise",
    )
    for (task, condition, step, minibatch_size), group in sorted(groups.items()):
        entry = {
            "task": task, "condition": condition, "step": step,
            "minibatch_size": minibatch_size, "n_seeds": len(group),
        }
        for metric in metrics:
            values = [row[metric] for row in group]
            entry[f"{metric}_mean"] = statistics.mean(values)
            entry[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        summary.append(entry)
    return summary


def run_paired_conflict(config: dict, output_dir: Path, make_plots: bool = True) -> list[dict]:
    """Run A unchanged; compare B conditions at even batch sizes using whole pairs."""
    return run(config, output_dir, make_plots, paired_conflict=True)


def run(
    config: dict, output_dir: Path, make_plots: bool = True, 
    paired_conflict: bool = False, compare_sampling: bool = False,
) -> list[dict]:
    if paired_conflict and compare_sampling:
        raise ValueError("Choose either paired-only sampling or a comparison, not both.")
    b_config = config
    if paired_conflict:
        even_sizes = tuple(size for size in config["minibatch_sizes"] if size % 2 == 0)
        if not even_sizes:
            raise ValueError("Paired conflict measurements need at least one even minibatch size.")
        b_config = {**config, "minibatch_sizes": even_sizes}
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # We added this to ensure that the experiment is deterministic and reproducible.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    # Now we create the whole dataset which is the runge target.
    x = torch.linspace(config["x_min"], config["x_max"], config["n_points"], dtype=torch.float64).reshape(-1, 1)
    y = runge(x)

    measurement_rows: list[dict] = []
    fit_rows: list[dict] = []
    dense_x = None
    if make_plots:
        dense_x = torch.linspace(config["x_min"], config["x_max"], 1001, dtype=torch.float64).reshape(-1, 1)

    # Now, we create a seperate run for each seed
    for seed in config["seeds"]:
        torch.manual_seed(seed)
        # Here we set up the model, optimizer, and training loop
        model = RungeMLP(config["hidden_widths"])
        optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"], momentum=0.0, weight_decay=0.0)
        training_generator = torch.Generator().manual_seed(seed + 100)
        checkpoints = set(range(0, config["steps"] + 1, config["checkpoint_every"])) | {config["steps"]}
        checkpoint_dir = output_dir / "checkpoints" / f"seed_{seed}"
        model.train()

        # We train the model
        for step in range(config["steps"] + 1):
            if step > 0:
                indices = torch.randint(config["n_points"], (config["train_batch_size"],), generator=training_generator)
                optimizer.zero_grad(set_to_none=True)
                loss = half_squared_loss(model(x[indices]), y[indices])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at seed {seed}, step {step}; lower the learning rate.")
                loss.backward()
                optimizer.step()
            if step in checkpoints:
                name = "theta_star.pt" if step == config["steps"] else f"step_{step:06d}.pt"
                save_checkpoint(model, checkpoint_dir / name, seed, step)
                measurement_rows.extend(measure(
                    model, x, y, config, seed, step, "A", "runge",
                    sampling_seed=seed + 100 + step,
                ))

                # Build B's targets from this checkpoint's predictions and
                # measure both conditions without updating the model.
                datasets = shared_minimum_datasets(model, x, config["delta"])
                for condition, (condition_x, condition_y) in datasets.items():
                    measurement_rows.extend(measure(
                        model, condition_x, condition_y, b_config, seed, step, "B", condition,
                        sampling_seed=seed + 100 + step,
                        paired=paired_conflict,
                        compare_pairs=compare_sampling and condition == "active_conflict",
                    ))

        # Keep fitted-curve data in memory for A's appendix figure.
        if dense_x is None:
            continue
        model.eval()
        with torch.no_grad():
            predictions = model(dense_x)
        fit_rows.extend([
            {"seed": seed, "x": x_i.item(), "prediction": prediction.item()}
            for x_i, prediction in zip(dense_x, predictions, strict=True)
        ])

    summary = summarize(measurement_rows)
    write_csv(output_dir / "summary.csv", summary)
    exact_fit_rows = {
        (row["step"], row["minibatch_size"]): row
        for row in summary if row["task"] == "B" and row["condition"] == "exact_fit"
    }
    for row in summary:
        if row["task"] != "B" or row["condition"] == "exact_fit":
            continue
        exact_fit = exact_fit_rows[(row["step"], row["minibatch_size"])]
        print(
            f"step={row['step']} | minibatch_size={row['minibatch_size']} | "
            f"exact_fit_noise={exact_fit['measured_noise_mean']:.6g} | "
            f"{row['condition']}_noise={row['measured_noise_mean']:.6g} | "
            f"independent_sampling_prediction={row['predicted_noise_mean']:.6g}",
            flush=True,
        )
    if make_plots and compare_sampling:
        from sgd_experiments.plotting import plot_a_fit, plot_conflict_noise
        plot_conflict_noise(output_dir, summary)
        plot_a_fit(output_dir, fit_rows)
    elif make_plots:
        from sgd_experiments.plotting import plot_results
        plot_results(output_dir, fit_rows, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tasks A and B from the SGD experiment proposal.")
    parser.add_argument(
        "--output-dir", type=Path,
        help="Explicit output directory; efaults to sgd_experiments/results/b_run_<timestamp>.",
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = Path("results") / f"b_run_{datetime.now():%Y%m%d_%H%M%S_%f}"
    try:
        print(f"Shared checkpoints and results: {output_dir}", flush=True)
        run(DEFAULT_CONFIG, output_dir, compare_sampling=True)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
