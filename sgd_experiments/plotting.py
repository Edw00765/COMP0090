"""The two report figures needed for proposal Tasks A and B."""
"""Also added figures for Task C"""

from collections import defaultdict
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


def _save(figure, output_dir: Path, name: str, pdf: PdfPages | None = None) -> None:
    figure.tight_layout()
    if pdf is None:
        figure.savefig(output_dir / f"{name}.pdf")
    else:
        pdf.savefig(figure)
    plt.close(figure)


def _group_bands(rows: list[dict], x_key: str, y_key: str):
    grouped: dict[float, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row[x_key]].append(row[y_key])
    x = np.array(sorted(grouped))
    mean = np.array([np.mean(grouped[value]) for value in x])
    std = np.array([
        np.std(grouped[value], ddof=1) if len(grouped[value]) > 1 else 0.0 for value in x
    ])
    return x, mean, std


def plot_results(output_dir: Path, fits: list[dict], summary: list[dict]) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    seed_count = len({row["seed"] for row in fits})
    band_label = f"Mean +/- 1 SD ({seed_count} seeds)"
    inputs, mean, std = _group_bands(fits, "x", "prediction")
    figure, axis = plt.subplots(figsize=(6.5, 4))
    axis.plot(inputs, 1 / (1 + inputs**2), color="black", linestyle="--", label="Target: 1 / (1 + x^2)")
    axis.plot(inputs, mean, label=band_label)
    axis.fill_between(inputs, mean - std, mean + std, alpha=0.2)
    axis.set(xlabel="Input x", ylabel="Prediction", title="A: final fitted curve")
    axis.legend()
    _save(figure, output_dir, "task_a_fit")

    # Compare both gradient quantities at a fixed measurement batch size.
    a_rows = sorted(
        [
            row for row in summary
            if row["task"] == "A" and row["minibatch_size"] == 16
        ],
        key = lambda row: row["step"],
    )

    steps = [row["step"] for row in a_rows]
    gradient_norms =  [row["full_gradient_norm_mean"] for row in a_rows]
    noise_rms = np.sqrt([row["measured_noise_mean"] for row in a_rows])

    figure, axis = plt.subplots(figsize=(6.5, 4))
    axis.semilogy(steps, gradient_norms, "o-", label="Full gradient norm")
    axis.semilogy(steps, noise_rms, "s-", label="Miniabtch noise RMS")
    axis.set(xlabel="SGD update", ylabel="gradient magnitude",
             title="A: gradient and smapling noise (batch size 16)")
    axis.legend()
    _save(figure, output_dir, "task_a_gradient_diagnostics")

    # Compare both B conditions at every configured minibatch size.
    b_rows = [row for row in summary if row["task"] == "B"]
    sizes = sorted({row["minibatch_size"] for row in b_rows})
    with PdfPages(output_dir / "task_b_noise.pdf") as pdf:
        for step in sorted({row["step"] for row in b_rows}):
            checkpoint_rows = [row for row in b_rows if row["step"] == step]
            columns = min(2, len(sizes))
            rows_count = (len(sizes) + columns - 1) // columns
            figure, axes = plt.subplots(rows_count, columns, figsize=(6.5 * columns, 4 * rows_count), squeeze=False)
            positions = np.arange(2)
            for axis, size in zip(axes.flat, sizes):
                rows = [
                    next(row for row in checkpoint_rows if row["condition"] == condition and row["minibatch_size"] == size)
                    for condition in ("exact_fit", "active_conflict")
                ]
                for offset, metric, marker, label in (
                    (-0.08, "measured_noise", "o", "Measured"),
                    (0.08, "predicted_noise", "s", "Covariance prediction"),
                ):
                    axis.errorbar(
                        positions + offset,
                        [row[f"{metric}_mean"] for row in rows],
                        yerr=[row[f"{metric}_std"] for row in rows],
                        fmt=marker, capsize=4, label=label,
                    )
                axis.set_xticks(positions, labels=["Exact fit", "Active conflict"])
                axis.set_xlim(-0.5, 1.5)
                axis.set(
                    ylabel="Gradient noise (mean +/- 1 SD)",
                    title=f"B: step {step}, m = {size}, {seed_count} seeds",
                )
                axis.axhline(0, color="0.7", linewidth=0.8)
                axis.legend()
            for axis in list(axes.flat)[len(sizes):]:
                axis.set_visible(False)
            _save(figure, output_dir, "task_b_noise", pdf)

def make_c_figure(x, masks, sensitivities, summary):
    
    #Show where conflicts are assigned and how noise scales with batch size.
    colours = {"centre": "#006C86", "edge": "#BA481C"}
    markers = {"centre": "o", "edge": "s"}
    fig = Figure(figsize=(10.4, 4.3), layout="constrained")
    left, right = fig.subplots(1, 2)
    grid = x[:, 0].numpy()
    mean_sensitivity = sensitivities.mean(dim=0).numpy()
    if len(sensitivities) > 1:
        sd = sensitivities.std(dim=0).numpy()
        left.fill_between(grid, mean_sensitivity - sd, mean_sensitivity + sd,
                          color="#B7C5D3", alpha=0.33, linewidth=0)
    left.plot(grid, mean_sensitivity, color="#748394", linewidth=1.35, zorder=1)
    for condition, mask in masks.items():
        colour = colours[condition]
        marker = markers[condition]
        selected = mask.numpy()
        left.scatter(grid[selected], mean_sensitivity[selected], s=15, color=colour,
                     marker=marker, label=f"{condition.title()} ({int(mask.sum())} pairs)")
        group = summary[summary["condition"] == condition].sort_values("minibatch_size")
        sizes = group["minibatch_size"].to_numpy()
        right.plot(sizes, group["predicted_noise_mean"], color=colour,
                   label=f"{condition.title()} prediction")
        right.errorbar(sizes, group["measured_noise_mean"],
                       yerr=group["measured_noise_std"].fillna(0).to_numpy(),
                       color=colour, fmt=marker, mfc="white", capsize=3,
                       label=f"{condition.title()} measured")

    left.set(title="Prediction sensitivity", xlabel="Runge input $x$",
             ylabel=r"Mean squared Jacobian norm $\|J_i\|_2^2$")
    right.set(title="Noise at the shared minimum", xlabel="Minibatch size $m$",
              ylabel=r"Gradient noise $V_m$", xscale="log", yscale="log")
    sizes = sorted(summary["minibatch_size"].unique())
    right.set_xticks(sizes, labels=[str(m) for m in sizes])
    right.minorticks_off()
    for axis in (left, right):
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=8.5)
    if len(sensitivities) > 1:
        fig.supxlabel(
            f"Means across {len(sensitivities)} paired seeds. Shading and error bars show one sample SD.",
            fontsize=9, color="#465364",
        )
    return fig


def plot_c_results(output_dir: Path, x, masks, sensitivities, summary) -> None:
    
    #Save the two-panel C figure as a vector PDF.
    figure = make_c_figure(x, masks, sensitivities, summary)
    figure.savefig(output_dir / "task_c_noise.pdf")
