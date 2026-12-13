"""Experiment C. Move the same 32 conflicts and predict minibatch noise."""

import argparse
import csv
import json
import shutil
import math
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sgd_experiments.B import DEFAULT_CONFIG, validate_config
from sgd_experiments.core_model import (
    estimate_noise,
    half_squared_loss,
    load_checkpoint,
    per_example_gradients,
    prediction_jacobian,
    shared_minimum_datasets,
)

# Save next to C.py regardless of the terminal working directory.
RESULTS_DIR = Path(__file__).resolve().parent / "results"
# Older A/B runs may be in the results folder at the project root.
LEGACY_RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
SAMPLING_SEED_OFFSET = 4_000_000


def location_masks(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Select 16 points on each side of zero, or at each end of the grid."""
    if x.shape != (129, 1) or not torch.allclose(x, -x.flip(0)):
        raise ValueError("C uses a symmetric grid with 129 points, as in proposal v3.")

    middle = len(x) // 2
    centre = torch.zeros(len(x), dtype=torch.bool)
    # Exclude x = 0 to keep the 32 selected locations symmetric.
    centre[middle - 16:middle] = True
    centre[middle + 1:middle + 17] = True

    edge = torch.zeros_like(centre)
    edge[:16] = True
    edge[-16:] = True
    return {"centre": centre, "edge": edge}


def measure_seed(model, x, masks, seed, config):
    """Use one fixed model and the same sequence of draws in both conditions."""
    delta = config["delta"]
    datasets = shared_minimum_datasets(model, x, delta)
    paired_x, exact_y = datasets["exact_fit"]
    _, conflict_y = datasets["active_conflict"]

    # J has one row per distinct input and one column per trainable parameter.
    jacobian = prediction_jacobian(model, x)
    sensitivity = jacobian.square().sum(dim=1)
    sampling_seed = SAMPLING_SEED_OFFSET + seed
    rows = []

    for condition, mask in masks.items():
        # Expand 129 location choices into 258 record choices, retaining a column.
        record_mask = mask.repeat_interleave(2).reshape(-1, 1)
        targets = torch.where(record_mask, conflict_y, exact_y)
        if targets.shape != (2 * len(x), 1) or (targets != exact_y).sum().item() != 64:
            raise ValueError("Each condition must change exactly 64 of the 258 labels.")
        with torch.no_grad():
            loss = half_squared_loss(model(paired_x), targets).item()

        # Predict from output derivatives before computing any loss gradients.
        jacobian_sum = sensitivity[mask].sum().item()
        single_draw_noise = delta**2 * jacobian_sum / len(x)
        gradients = per_example_gradients(model, paired_x, targets)
        full_gradient_norm = gradients.mean(dim=0).norm().item()
        expected_loss = 32 * delta**2 / (2 * len(x))
        if not math.isclose(loss, expected_loss, rel_tol=1e-11, abs_tol=1e-15):
            raise ValueError(f"Unexpected minimum loss for {condition}, seed {seed}.")
        if not math.isfinite(full_gradient_norm) or full_gradient_norm > 1e-10:
            raise ValueError(f"Full gradient is too large for {condition}, seed {seed}.")

        estimates = estimate_noise(
            gradients=gradients,
            minibatch_sizes=config["minibatch_sizes"],
            num_minibatch=config["num_minibatch"],
            seed=sampling_seed,
            chunk_size=config["chunk_size"],
        )
        for estimate in estimates:
            m = estimate["minibatch_size"]
            jacobian_noise = single_draw_noise / m
            covariance_noise = estimate["predicted_noise"]
            # These two exact calculations must agree up to floating-point error.
            if not math.isclose(jacobian_noise, covariance_noise, rel_tol=1e-10, abs_tol=1e-15):
                raise ValueError(f"Jacobian check failed for {condition}, seed {seed}, m={m}.")
            relative_error = abs(estimate["measured_noise"] - jacobian_noise) / jacobian_noise
            rows.append({
                "task": "C",
                "condition": condition,
                "seed": seed,
                "sampling_seed": sampling_seed,
                "step": config["steps"],
                "n_points": len(x),
                "n_conflict_pairs": mask.sum().item(),
                "delta": delta,
                "loss": loss,
                "full_gradient_norm": full_gradient_norm,
                "minibatch_size": m,
                "num_minibatch": estimate["num_minibatch"],
                "jacobian_sum": jacobian_sum,
                "measured_noise": estimate["measured_noise"],
                "predicted_noise": jacobian_noise,
                "covariance_noise": covariance_noise,
                "mc_standard_error": estimate["mc_standard_error"],
                "relative_error": relative_error,
            })
    return rows, sensitivity


def load_reference(ab_dir, seed, config):
    """Read the final checkpoint for one training seed."""
    path = ab_dir / "checkpoints" / f"seed_{seed}" / "theta_star.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run Experiment B first or check --ab-dir.")
    metadata = torch.load(path, map_location="meta", weights_only=True)
    if metadata["seed"] != seed or metadata["step"] != config["steps"]:
        raise ValueError(f"Training seed or step mismatch in {path}.")
    if tuple(metadata["hidden_widths"]) != tuple(config["hidden_widths"]):
        raise ValueError(f"Network width mismatch in {path}.")
    return load_checkpoint(path)


def collect_measurements(config, ab_dir):
    """Regenerate the label centres and Jacobian at each seed's reference model."""
    validate_config(config)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x = torch.linspace(
        config["x_min"], config["x_max"], config["n_points"], dtype=torch.float64
    ).reshape(-1, 1)
    masks = location_masks(x)
    rows, sensitivities = [], []
    for seed in config["seeds"]:
        print(f"[C] Measuring seed {seed}...", flush=True)
        model = load_reference(ab_dir, seed, config)
        seed_rows, sensitivity = measure_seed(model, x, masks, seed, config)
        rows.extend(seed_rows)
        sensitivities.append(sensitivity)
        print(f"Training seed {seed} completed with {len(seed_rows)} measurements.")

    frame = pd.DataFrame(rows)
    expected = len(config["seeds"]) * len(masks) * len(config["minibatch_sizes"])
    if len(frame) != expected or frame.duplicated(["seed", "condition", "minibatch_size"]).any():
        raise ValueError("Incomplete or duplicate measurements.")
    return frame, x, masks, torch.stack(sensitivities)


def condition_summary(frame):
    """Aggregate over training seeds separately for each condition and size."""
    metrics = [
        "loss", "full_gradient_norm", "measured_noise", "predicted_noise",
        "covariance_noise", "mc_standard_error", "relative_error",
    ]
    groups = frame.groupby(["task", "condition", "step", "minibatch_size"])
    summary = groups[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "n_seeds", groups["seed"].nunique())
    return summary.reset_index()


def paired_comparisons(frame):
    """Compare edge and centre on the same checkpoint and the same random draws."""
    keys = ["seed", "sampling_seed", "minibatch_size"]
    metrics = ["measured_noise", "predicted_noise"]
    wide = frame.pivot(index=keys, columns="condition", values=metrics)
    if wide.isna().any().any() or set(wide.columns.levels[1]) != {"centre", "edge"}:
        raise ValueError("Each seed and batch size must have both conditions.")

    paired = pd.DataFrame(index=wide.index)
    for kind in ("measured", "predicted"):
        centre = wide[(f"{kind}_noise", "centre")]
        edge = wide[(f"{kind}_noise", "edge")]
        paired[f"{kind}_centre"] = centre
        paired[f"{kind}_edge"] = edge
        paired[f"{kind}_gap"] = edge - centre
        # A zero measured denominator makes that seed's ratio undefined.
        paired[f"{kind}_ratio"] = edge / centre.where(centre > 0)

    paired = paired.reset_index()
    groups = paired.groupby("minibatch_size")
    summary = groups["seed"].nunique().to_frame("n_seeds")
    for kind in ("measured", "predicted"):
        for metric in ("gap", "ratio"):
            column = f"{kind}_{metric}"
            summary[f"{column}_mean"] = groups[column].mean()
            summary[f"{column}_std"] = groups[column].std()
        summary[f"{kind}_ratio_count"] = groups[f"{kind}_ratio"].count()
        # The mean of paired ratios and the ratio of group means differ in general.
        centre_mean = groups[f"{kind}_centre"].mean()
        summary[f"{kind}_ratio_of_means"] = (
            groups[f"{kind}_edge"].mean() / centre_mean.where(centre_mean > 0)
        )
    return paired, summary.reset_index()


def loglog_fits(summary):
    """Fit log10 of the cross-seed mean against log10 of the batch size."""
    fits = []
    for condition, group in summary.groupby("condition"):
        for kind in ("measured", "predicted"):
            noise = group[f"{kind}_noise_mean"]
            valid = noise > 0
            slope, intercept = np.nan, np.nan
            if valid.sum() >= 2:
                slope, intercept = np.polyfit(
                    np.log10(group.loc[valid, "minibatch_size"]), np.log10(noise[valid]), 1
                )
            fits.append({
                "condition": condition, "source": kind, "n_sizes": int(valid.sum()),
                "slope": slope, "intercept_log10": intercept,
            })
    return pd.DataFrame(fits)


def checkpoint_names(config):
    """Mirror the A/B schedule. The final state is named theta_star.pt."""
    for step in range(0, config["steps"], config["checkpoint_every"]):
        yield step, f"step_{step:06d}.pt"
    yield config["steps"], "theta_star.pt"


def archive_checkpoints(ab_dir, stage, config):
    """Archive actual A/B states without retraining or changing the source files."""
    for seed in config["seeds"]:
        relative = Path("checkpoints") / f"seed_{seed}"
        (stage / relative).mkdir(parents=True, exist_ok=True)
        for step, filename in checkpoint_names(config):
            source = Path(ab_dir) / relative / filename
            if not source.is_file():
                raise FileNotFoundError(
                    f"Missing checkpoint: {source}. Choose a complete A/B run with --ab-dir."
                )
            saved = torch.load(source, map_location="meta", weights_only=True)
            if (saved["step"] != step or saved["seed"] != seed or
                    tuple(saved["hidden_widths"]) != tuple(config["hidden_widths"])):
                raise ValueError(f"Checkpoint metadata mismatch: {source}")
            shutil.copyfile(source, stage / relative / filename)


def complete_ab_run(folder, config):
    """A C run also contains checkpoints. Only a B summary qualifies as an A/B source."""
    summary_file = folder / "summary.csv"
    if not summary_file.is_file():
        return False
    with summary_file.open(newline="", encoding="utf-8-sig") as handle:
        if not any(row.get("task") == "B" for row in csv.DictReader(handle)):
            return False
    return all((folder / "checkpoints" / f"seed_{seed}" / filename).is_file()
               for seed in config["seeds"] for _, filename in checkpoint_names(config))


def save_results_notebook(output_dir, tables):
    """Store readable tables and all five full-precision data frames in a single notebook."""
    records = tables["per_seed"]
    stats = tables["summary"].set_index(["condition", "minibatch_size"])
    paired = tables["paired_by_seed"].sort_values(["seed", "minibatch_size"])
    contrasts = tables["paired_summary"].set_index("minibatch_size").sort_index()
    setup = records.iloc[0]
    sizes = list(contrasts.index)
    seeds = sorted(records.seed.unique())
    cells = []

    def markdown(text):
        cells.append({"cell_type": "markdown", "metadata": {},
                      "id": f"report-{len(cells)}", "source": text})

    def show_table(title, headers, rows, first_left=False):
        def line(values):
            return "| " + " | ".join(map(str, values)) + " |"

        aligns = ["---:"] * len(headers)
        if first_left:
            aligns[0] = ":---"
        lines = [title, "", line(headers), line(aligns)]
        lines.extend(line(row) for row in rows)
        markdown("\n".join(lines))

    def number(value, digits=3):
        return f"{value:.{digits}f}" if np.isfinite(value) else "N/A"

    def mean_sd(row, field, scale=1):
        mean, std = row[field + "_mean"], row[field + "_std"]
        return f"{number(mean * scale)} ± {number(std * scale)}"

    markdown("# Experiment C · Gradient noise at a shared minimum")
    show_table("## Experiment settings", ["Parameter", "Value"], [
        ["Training seeds", ", ".join(map(str, seeds))],
        ["Batch sizes", ", ".join(map(str, sizes))],
        ["Reference model", f"A/B checkpoint at step {int(setup.step):,}"],
        ["Grid points", int(setup.n_points)],
        ["Conflicting pairs per condition", int(setup.n_conflict_pairs)],
        ["Label offset", f"±{setup.delta:g}"],
        ["Minibatches per estimate", f"{int(setup.num_minibatch):,}"],
    ], first_left=True)

    groups = ("centre", "edge")
    sources = ("measured", "predicted")
    markdown("## Batch size summary\n\n**Mean ± sample SD** across training seeds")
    show_table("### Gradient noise (10⁻³)",
               ["Batch size", "Centre measured", "Centre Jacobian", "Edge measured", "Edge Jacobian"],
               [[m] + [mean_sd(stats.loc[(group, m)], kind + "_noise", 1000)
                       for group in groups for kind in sources] for m in sizes])
    show_table("### Paired differences and ratios",
               ["Batch size", "Measured gap (10⁻³)", "Predicted gap (10⁻³)",
                "Measured ratio", "Predicted ratio"],
               [[m] + [mean_sd(contrasts.loc[m], f"{kind}_{metric}", scale)
                       for metric, scale in (("gap", 1000), ("ratio", 1))
                       for kind in sources] for m in sizes])
    show_table("### Edge / centre", ["Batch size", "Mean of paired ratios", "Ratio of group means",
                                  "Valid paired ratios"],
               [[m, number(r.measured_ratio_mean, 5), number(r.measured_ratio_of_means, 5),
                 int(r.measured_ratio_count)] for m, r in contrasts.iterrows()])
    show_table("### Log-log fits of mean noise against batch size",
               ["Location", "Source", "Sizes", "Slope", "Intercept (log₁₀)"],
               [[r.condition.title(), r.source.title(), r.n_sizes, number(r.slope, 5),
                 number(r.intercept_log10, 5)] for r in tables["loglog_fits"].itertuples()],
               first_left=True)
    checks = []
    for group in groups:
        subset = records.loc[records.condition == group]
        discrepancy = (subset.predicted_noise - subset.covariance_noise).abs()
        checks.append([group.title(), number(subset.loss.mean(), 8),
                       f"{subset.full_gradient_norm.max():.3e}", f"{discrepancy.max():.3e}"])
    show_table("### Numerical checks",
               ["Location", "Mean loss", "Max full gradient norm", "Max absolute prediction discrepancy"],
               checks, first_left=True)

    markdown("## Results by training seed\n\nNoise and gaps in units of 10⁻³ · "
             "Gap = edge − centre · Ratio = edge / centre")
    # Split wide tables so every estimate is visible on a laptop screen.
    for seed, block in paired.groupby("seed", sort=True):
        noise, effects = [], []
        for r in block.itertuples(index=False):
            noise.append([r.minibatch_size] + [
                number(1000 * getattr(r, f"{kind}_{group}"), 4)
                for group in groups for kind in sources
            ])
            effects.append([r.minibatch_size, number(1000 * r.measured_gap, 4),
                            number(1000 * r.predicted_gap, 4), number(r.measured_ratio),
                            number(r.predicted_ratio)])
        show_table(f"### Seed {seed} · Gradient noise",
                   ["Batch size", "Centre measured", "Centre Jacobian", "Edge measured", "Edge Jacobian"],
                   noise)
        show_table(f"#### Seed {seed} · Paired comparison",
                   ["Batch size", "Measured gap", "Predicted gap", "Measured ratio", "Predicted ratio"],
                   effects)

    # Markdown is readable immediately. The last optional cell reloads the unrounded
    # CSV data from an embedded snapshot, without files, PyTorch or model training.
    names = ("per_seed", "summary", "paired_by_seed", "paired_summary", "loglog_fits")
    show_table("## Full-precision data", ["Data frame", "Rows", "Columns"],
               [[f"\x60{name}\x60", *tables[name].shape] for name in names], first_left=True)
    code = ["# Run this cell to load the five embedded tables as pandas DataFrames.",
            "from io import StringIO", "import pandas as pd", "", "tables = {}"]
    for name in names:
        csv_text = tables[name].to_csv(index=False, lineterminator="\n")
        code += [f"tables[{name!r}] = {name} = pd.read_csv(StringIO("]
        code += ["    " + repr(line) for line in csv_text.splitlines(keepends=True)]
        code += ['), float_precision="round_trip")', ""]
    code += ["# Example: show one seed with its original precision.",
             "# paired_by_seed.loc[paired_by_seed['seed'] == 0]"]
    cells.append({"cell_type": "code", "id": "embedded-tables",
                  "execution_count": None, "outputs": [],
                  "metadata": {"jupyter": {"source_hidden": True}}, "source": "\n".join(code)})
    notebook = {
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
    }
    path = Path(output_dir) / "task_c_results.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")



def export_results(output_dir, config, tables, x, masks, sensitivities, make_plots=True,
                   *, ab_dir, save_config=False):
    """Write all outputs together in a new directory."""
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists. Choose a new output folder.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        archive_checkpoints(ab_dir, stage, config)
        for name, table in tables.items():
            table.to_csv(stage / f"{name}.csv", index=False)
        if save_config:
            settings = dict(config, sampling_seed_offset=SAMPLING_SEED_OFFSET)
            (stage / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        save_results_notebook(stage, tables)
        if make_plots:
            from sgd_experiments.plotting import plot_c_results

            plot_c_results(stage, x, masks, sensitivities, tables["summary"])
        stage.rename(output_dir)


def run(config: dict, ab_dir: Path, output_dir: Path, make_plots: bool = True,
        *, save_config: bool = False) -> list[dict]:
    """Run C on the group's A/B checkpoints and return the condition summaries."""
    if Path(output_dir).exists():
        raise FileExistsError(f"{output_dir} already exists. Choose a new --output-dir.")
    frame, x, masks, sensitivities = collect_measurements(config, Path(ab_dir))
    summary = condition_summary(frame)
    paired, paired_summary = paired_comparisons(frame)
    fits = loglog_fits(summary)
    tables = {
        "per_seed": frame, "summary": summary, "paired_by_seed": paired,
        "paired_summary": paired_summary, "loglog_fits": fits,
    }
    export_results(output_dir, config, tables, x, masks, sensitivities, make_plots,
                   ab_dir=ab_dir, save_config=save_config)
    return summary.to_dict("records")


def latest_ab_dir(config, results_dir=None):
    """Select a completed default A/B run. Explicit --ab-dir always takes priority."""
    # The original B.py used the terminal working directory. VS Code may
    # launch it from the repository root or from the folder of the script.
    roots = ([Path(results_dir)] if results_dir is not None else
             [RESULTS_DIR, LEGACY_RESULTS_DIR])
    folders = [folder for root in roots for folder in (root / "ab", *root.glob("run_*"))]
    candidates = [folder for folder in folders if complete_ab_run(folder, config)]
    if not candidates:
        raise FileNotFoundError(
            f"No completed A/B run found in {', '.join(map(str, roots))}. Run B.py to completion first "
            "or use --ab-dir to select a directory with all step and final checkpoints."
        )
    return max(candidates, key=lambda folder: (folder / "summary.csv").stat().st_mtime_ns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ab-dir", type=Path,
                        help="A/B directory containing checkpoints/ (default: latest complete project run).")
    parser.add_argument("--output-dir", type=Path,
                        help="A new directory. By default, use sgd_experiments/results/c_run_<timestamp>.")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip the noise figure. Keep the notebook, CSVs and checkpoints.")
    parser.add_argument("--save-config", action="store_true",
                        help="Optionally write config.json alongside the results.")
    args = parser.parse_args()
    output_dir = args.output_dir or RESULTS_DIR / f"c_run_{datetime.now():%Y%m%d_%H%M%S_%f}"
    try:
        ab_dir = args.ab_dir or latest_ab_dir(DEFAULT_CONFIG)        
        summary = run(DEFAULT_CONFIG, ab_dir, output_dir, make_plots=not args.no_plots,
                      save_config=args.save_config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for row in summary:
        print(f"{row['condition']:6s} m={row['minibatch_size']:2d} | "
              f"measured={row['measured_noise_mean']:.6g} | "
              f"SD={row['measured_noise_std']:.4g} | "
              f"Jacobian={row['predicted_noise_mean']:.6g}")
    print(f"C results saved in {output_dir.resolve()}")
    print("Results notebook:", output_dir.resolve() / "task_c_results.ipynb")


if __name__ == "__main__":
    main()
