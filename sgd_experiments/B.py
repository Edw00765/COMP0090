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
    # Allow VS Code's Run Python File as well as python -m sgd_experiments.B.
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

# Experiment settings; edit these values or pass a complete dictionary to run().
DEFAULT_CONFIG = {
    "seeds": (0, 1, 2, 3, 4),
    "n_points": 129,
    "x_min": -5.0,
    "x_max": 5.0,
    "hidden_widths": (32, 32),
    "steps": 5000,
    "learning_rate": 0.02,
    "train_batch_size": 16,
    "minibatch_sizes": (1, 4, 16, 64),
    "num_minibatch": 4096,
    "chunk_size": 256,
    "checkpoint_every": 1000,
    "delta": 0.1,
}


def validate_config(config: dict) -> None:
    unknown = config.keys() - DEFAULT_CONFIG.keys()
    if unknown:
        raise ValueError(f"Unknown configuration settings: {', '.join(sorted(unknown))}")
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("Provide at least one seed, without duplicates.")
    if any(seed < 0 or seed >= 2**63 - 3_000_000 for seed in config["seeds"]):
        raise ValueError("Seeds must be nonnegative and below 2**63 - 3000000.")
    if config["n_points"] < 2 or not math.isfinite(config["x_min"]) or not math.isfinite(config["x_max"]):
        raise ValueError("Need at least two points and finite input bounds.")
    if config["x_min"] >= config["x_max"]:
        raise ValueError("x_min must be less than x_max.")
    if not config["hidden_widths"] or any(width < 1 for width in config["hidden_widths"]):
        raise ValueError("Provide positive hidden-layer widths.")
    if min(config["steps"], config["train_batch_size"], config["checkpoint_every"]) < 1:
        raise ValueError("Steps, batch size and checkpoint interval must be positive.")
    if not math.isfinite(config["learning_rate"]) or config["learning_rate"] <= 0:
        raise ValueError("The learning rate must be finite and positive.")
    if not math.isfinite(config["delta"]) or config["delta"] <= 0:
        raise ValueError("delta must be finite and positive.")
    if config["num_minibatch"] < 2 or not config["minibatch_sizes"] or any(m < 1 for m in config["minibatch_sizes"]):
        raise ValueError("Need positive measurement batch sizes and at least two draws.")
    if len(set(config["minibatch_sizes"])) != len(config["minibatch_sizes"]):
        raise ValueError("Measurement batch sizes must be distinct.")
    if config["chunk_size"] < 1:
        raise ValueError("chunk_size must be positive.")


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
) -> list[dict]:
    # First, we calculate a loss gradient for every record in respect to all model parameters, which is stored in the variable gradients
    gradients = per_example_gradients(model, x, y)
    # Then, we calculate the norm of the average gradient across all records to get the full dataset gradient norm (essentially the gradient of the full dataset)
    full_gradient_norm = gradients.mean(dim=0).norm().item()
    with torch.no_grad():
        loss = half_squared_loss(model(x), y).item() # Then we calculate the full dataset loss here.
    rows = []
    for estimate in estimate_noise(
        gradients=gradients,
        minibatch_sizes=config["minibatch_sizes"],
        num_minibatch=config["num_minibatch"],
        seed=sampling_seed,
        chunk_size=config["chunk_size"],
    ):
        row = {
            "task": task,
            "condition": condition,
            "seed": seed,
            "step": step,
            "loss": loss,
            "full_gradient_norm": full_gradient_norm,
            "minibatch_size": estimate["minibatch_size"],
            "measured_noise": estimate["measured_noise"],
            "predicted_noise": estimate["predicted_noise"],
        }
        rows.append(row)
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


def run(config: dict, output_dir: Path, make_plots: bool = True) -> list[dict]:
    # First, we simply prepare the experiment by validating the config and creating an output folder
    validate_config(config)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # We added this to ensure that the experiment is deterministic and reproducible.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    # Now we create the whole dataset which is the runge target.
    x = torch.linspace(config["x_min"], config["x_max"], config["n_points"], dtype=torch.float64).reshape(-1, 1)
    y = runge(x)

    # dense_x is used to plot the fitted curve later
    dense_x = torch.linspace(config["x_min"], config["x_max"], 1001, dtype=torch.float64).reshape(-1, 1)

    measurement_rows: list[dict] = []
    fit_rows: list[dict] = []

    # Now, we create a seperate run for each seed
    for seed in config["seeds"]:
        torch.manual_seed(seed)
        # Here we set up the model, optimizer, and training loop
        model = RungeMLP(config["hidden_widths"])
        optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"], momentum=0.0, weight_decay=0.0)
        training_generator = torch.Generator().manual_seed(seed + 1_000_000)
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
                    sampling_seed=seed + 2_000_000 + step,
                ))

                # Build B's targets from this checkpoint's predictions and
                # measure both conditions without updating the model.
                datasets = shared_minimum_datasets(model, x, config["delta"])
                for condition, (condition_x, condition_y) in datasets.items():
                    measurement_rows.extend(measure(
                        model, condition_x, condition_y, config, seed, step, "B", condition,
                        sampling_seed=seed + 3_000_000 + step,
                    ))

        # Keep fitted-curve data in memory for A's appendix figure.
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
        if row["task"] != "B" or row["condition"] != "active_conflict":
            continue
        exact_fit = exact_fit_rows[(row["step"], row["minibatch_size"])]
        print(
            f"step={row['step']} | minibatch_size={row['minibatch_size']} | "
            f"exact_fit_noise={exact_fit['measured_noise_mean']:.6g} | "
            f"conflicting_noise={row['measured_noise_mean']:.6g} | "
            f"expected_noise={row['predicted_noise_mean']:.6g}",
            flush=True,
        )
    if make_plots:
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
        run(DEFAULT_CONFIG, output_dir)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
