from collections import defaultdict
from pathlib import Path

import matplotlib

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

    _plot_noise(output_dir, "task_b_noise", "B", {
        "Exact fit": _condition_rows(summary, "exact_fit"),
        "Active conflict": _condition_rows(summary, "active_conflict"),
    })


def _condition_rows(summary: list[dict], condition: str) -> dict:
    return {
        (row["step"], row["minibatch_size"]): row
        for row in summary if row["task"] == "B" and row["condition"] == condition
    }


def plot_conflict_noise(output_dir: Path, independent: list[dict], paired: list[dict] | None = None) -> None:
    """Show all checkpoints on one scale, with one column per sampling condition."""
    conditions = {
        "Exact fit": _condition_rows(independent, "exact_fit"),
        "Paired active conflict": _condition_rows(independent, "paired_active_conflict")
        if paired is None else _condition_rows(paired, "active_conflict"),
        "Random active conflict": _condition_rows(independent, "active_conflict"),
    }
    exact = conditions["Exact fit"]
    steps = sorted({step for step, _ in exact})
    sizes = sorted({size for _, size in exact})
    seed_count = next(iter(exact.values()))["n_seeds"]
    height = 2.1 * len(steps) + 2
    figure, axes = plt.subplots(len(steps), 3, figsize=(13, height), sharey=True, squeeze=False)
    figure.subplots_adjust(left=0.105, right=0.985, top=1 - 1.45 / height,
                           bottom=0.75 / height, hspace=0.36, wspace=0.12)
    figure.suptitle("Minibatch gradient noise by checkpoint", y=1 - 0.12 / height,
                    fontsize=17, fontweight="bold")
    figure.supylabel("Gradient noise", x=0.01)
    figure.supxlabel("Minibatch size", y=0.12 / height)
    for column, (title, data) in enumerate(conditions.items()):
        axes[0, column].set_title(title, pad=12, fontweight="bold")
        for row, step in enumerate(steps):
            axis = axes[row, column]
            if column == 0:
                axis.set_ylabel(f"Step {step:,}", fontweight="bold", labelpad=10)
            positions = [i for i, size in enumerate(sizes) if (step, size) in data]
            records = [data[step, sizes[i]] for i in positions]
            for offset, metric, marker, color, label in (
                (-0.085, "measured_noise", "o", "#1669a7", "Measured"),
                (0.085, "predicted_noise", "s", "#d05b20", "Independent sampling prediction"),
            ):
                axis.errorbar(
                    np.array(positions) + offset,
                    [record[f"{metric}_mean"] for record in records],
                    yerr=[record[f"{metric}_std"] for record in records],
                    fmt=marker, color=color, markersize=5, capsize=3, label=label,
                )
            for i in range(len(sizes)):
                if i not in positions:
                    axis.annotate("N/A", (i, 0), ha="center", va="bottom", color="0.4")
            axis.set_xticks(range(len(sizes)), labels=sizes)
            axis.set_xlim(-0.5, len(sizes) - 0.5)
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#dce3ea")
            axis.tick_params(length=0, pad=5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.45 / height),
                  ncol=2, frameon=False, title=f"Mean ± 1 SD across {seed_count} seeds")
    figure.savefig(output_dir / "task_b_noise.png", dpi=180)
    plt.close(figure)


def _plot_noise(output_dir: Path, name: str, title: str, series: dict) -> None:
    # Odd sizes have no paired counterpart.
    left, right = series.values()
    common = left.keys() & right.keys()
    with PdfPages(output_dir / f"{name}.pdf") as pdf:
        for step in sorted({step for step, _ in common}):
            sizes = sorted(size for checkpoint, size in common if checkpoint == step)
            columns = min(2, len(sizes))
            rows_count = (len(sizes) + columns - 1) // columns
            figure, axes = plt.subplots(rows_count, columns, figsize=(6.5 * columns, 4 * rows_count), squeeze=False)
            positions = np.arange(2)
            for axis, size in zip(axes.flat, sizes):
                rows = [left[step, size], right[step, size]]
                seed_count = rows[0]["n_seeds"]
                for offset, metric, marker, label in (
                    (-0.08, "measured_noise", "o", "Measured"),
                    (0.08, "predicted_noise", "s", "Independent sampling prediction"),
                ):
                    axis.errorbar(
                        positions + offset,
                        [row[f"{metric}_mean"] for row in rows],
                        yerr=[row[f"{metric}_std"] for row in rows],
                        fmt=marker, capsize=4, label=label,
                    )
                axis.set_xticks(positions, labels=list(series))
                axis.set_xlim(-0.5, 1.5)
                axis.set(
                    ylabel="Gradient noise (mean +/- 1 SD)",
                    title=f"{title}: step {step}, m = {size}, {seed_count} seeds",
                )
                axis.axhline(0, color="0.7", linewidth=0.8)
                axis.legend()
            for axis in list(axes.flat)[len(sizes):]:
                axis.set_visible(False)
            _save(figure, output_dir, name, pdf)
