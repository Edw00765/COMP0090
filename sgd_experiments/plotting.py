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


def _save_pair(figure, path):
    path = Path(path)
    figure.savefig(path)
    figure.savefig(path.with_suffix(".png"), dpi=160)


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


# A's appendix figure: the network's fitted curve (mean +/- 1 SD over seeds) against the Runge target.
def plot_a_fit(output_dir: Path, fits: list[dict]) -> None:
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


def plot_results(output_dir: Path, fits: list[dict], summary: list[dict]) -> None:
    plot_a_fit(output_dir, fits)
    a_rows = sorted(
        (row for row in summary if row["task"] == "A" and row["minibatch_size"] == 16),
        key=lambda row: row["step"],
    )
    if a_rows:
        steps = [row["step"] for row in a_rows]
        gradient_norms = [row["full_gradient_norm_mean"] for row in a_rows]
        noise_rms = np.sqrt([row["measured_noise_mean"] for row in a_rows])
        figure, axis = plt.subplots(figsize=(6.5, 4))
        axis.semilogy(steps, gradient_norms, "o-", label="Full gradient norm")
        axis.semilogy(steps, noise_rms, "s-", label="Minibatch noise RMS")
        axis.set(xlabel="SGD update", ylabel="Gradient magnitude",
                 title="A: gradient and sampling noise (batch size 16)")
        axis.legend()
        _save(figure, output_dir, "task_a_gradient_diagnostics")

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


def make_c_figure(x, masks, sensitivities, summary):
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
    figure = make_c_figure(x, masks, sensitivities, summary)
    figure.savefig(output_dir / "task_c_noise.pdf")


def plot_c2_results(path, summary):
    plot = Figure(figsize=(6.4, 4.1), layout="constrained")
    ax = plot.subplots()
    styles = [("inactive", "#09736b", "s"), ("active", "#bd501e", "o")]
    for gate, colour_code, marker in styles:
        gate_stats = summary[summary.condition == gate].sort_values("minibatch_size")
        sizes = gate_stats.minibatch_size
        ax.plot(sizes, gate_stats.predicted_noise_mean, color=colour_code, lw=1.5,
                label=f"{gate.title()} | theory")
        ax.errorbar(sizes, gate_stats.measured_noise_mean, yerr=gate_stats.measured_noise_std.fillna(0),
                    color=colour_code, fmt=marker, mfc="white", capsize=3,
                    label=f"{gate.title()} | measured")
    ax.set(xscale="log", xlabel="Minibatch size m", ylabel="Gradient noise V(m)",
           title="C2   A conflict behind a closed ReLU has zero gradient noise")
    ax.set_xticks(sizes, labels=[str(size) for size in sizes])
    ax.minorticks_off()
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, fontsize=9)
    plot.supxlabel("The model is fixed. Error bars show one SD over sampling seeds.", fontsize=9)
    plot.savefig(path)


D_COLOURS = {"individual_votes": "#BA481C", "mean_labels": "#006C86"}
D_NAMES = {"individual_votes": "Individual votes", "mean_labels": "Agreeing (mean) labels"}


def _d_style(axis, sizes) -> None:
    axis.set_xscale("log")
    axis.set_xticks(sizes, labels=[str(m) for m in sizes])
    axis.minorticks_off()
    axis.grid(axis="y", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=8.5)


def plot_d_noise(output_dir: Path, summary) -> None:
    fig = Figure(figsize=(5.6, 4.3), layout="constrained")
    axis = fig.subplots()
    for condition, colour in D_COLOURS.items():
        group = summary[summary["condition"] == condition].sort_values("minibatch_size")
        axis.errorbar(group["minibatch_size"], group["measured_noise_mean"],
                      yerr=group["measured_noise_std"].fillna(0).to_numpy(), color=colour,
                      fmt="o-", mfc="white", capsize=3, label=D_NAMES[condition])
    axis.set(title="Gradient noise at the minimum", xlabel="Minibatch size $m$", ylabel=r"Gradient noise $V_m$")
    _d_style(axis, sorted(summary["minibatch_size"].unique()))
    seeds = int(summary["n_seeds"].max())
    fig.supxlabel(f"Same photos and records in both conditions. Mean ± 1 SD over {seeds} head initialisations.",
                  fontsize=8.5, color="#465364")
    fig.savefig(output_dir / "task_d_noise.pdf")


def plot_d_noise_appendix(output_dir: Path, summary) -> None:
    fig = Figure(figsize=(5.6, 4.3), layout="constrained")
    axis = fig.subplots()
    group = summary[summary["condition"] == "individual_votes"].sort_values("minibatch_size")
    colour = D_COLOURS["individual_votes"]
    axis.plot(group["minibatch_size"], group["predicted_noise_mean"], color=colour, label="Closed form")
    axis.errorbar(group["minibatch_size"], group["measured_noise_mean"],
                  yerr=group["measured_noise_std"].fillna(0).to_numpy(), color=colour,
                  fmt="o", mfc="white", capsize=3, label="Measured (minibatch draws)")
    axis.set(title="Individual votes: measured vs closed form", xlabel="Minibatch size $m$",
             ylabel=r"Gradient noise $V_m$", yscale="log")
    _d_style(axis, sorted(summary["minibatch_size"].unique()))
    fig.savefig(output_dir / "task_d_noise_appendix.pdf")


def plot_d_per_image(output_dir: Path, per_image) -> None:
    photos = per_image.groupby("cifar_index")[["p", "measured_contribution", "jacobian_sq_norm"]].mean()
    fig = Figure(figsize=(5.8, 4.3), layout="constrained")
    axis = fig.subplots()
    points = axis.scatter(photos["p"], photos["measured_contribution"], c=photos["jacobian_sq_norm"],
                          cmap="viridis", s=16, alpha=0.85)
    axis.set(title="Which photos make the noise", xlabel="Share of people who said cat, $p_i$",
             ylabel="Photo's gradient noise (per vote)", xlim=(-0.03, 1.03))
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.2)
    fig.colorbar(points, ax=axis, label=r"Model sensitivity $\|J_i\|_2^2$")
    fig.savefig(output_dir / "task_d_per_image.pdf")


def plot_d_examples(output_dir: Path, examples: list[dict]) -> None:
    rows = [[e for e in examples if e["unanimous"]], [e for e in examples if not e["unanimous"]]]
    columns = max(len(row) for row in rows)
    fig = Figure(figsize=(1.7 * columns, 4.5), layout="constrained")
    axes = fig.subplots(2, columns, squeeze=False)
    for row_axes, row, heading in zip(axes, rows, ("Everyone agreed", "People disagreed")):
        for axis, example in zip(row_axes, row):
            axis.imshow(example["image"], interpolation="nearest")
            axis.set_title(f"{example['p']:.0%} cat\n({example['cat_votes']}/{example['votes']} votes)", fontsize=9)
            axis.set_xlabel(f"official: {example['label']}", fontsize=8, color="#465364")
        for axis in row_axes:
            axis.set_xticks([])
            axis.set_yticks([])
        row_axes[0].set_ylabel(heading, fontsize=10)
    fig.savefig(output_dir / "task_d_examples.pdf")


def plot_d_results(output_dir: Path, summary, per_image, examples) -> None:
    plot_d_noise(output_dir, summary)
    plot_d_noise_appendix(output_dir, summary)
    plot_d_per_image(output_dir, per_image)
    plot_d_examples(output_dir, examples)


VOTE_NAMES = {"exact": "MSE, exact fit", "imperfect": "MSE, imperfect fit",
         "binary": "Binary cross-entropy", "softmax": "Ten-class cross-entropy"}
BLUE, RUST, TEAL, GREY = "#1E5982", "#BE4E20", "#006878", "#425363"


def _vote_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.21)
    ax.tick_params(labelsize=9)


def plot_vote_results(folder, summary, photos, *, synthetic=False):
    tag = ("Synthetic test   /   " if synthetic else "") + folder.name
    batch_sizes = sorted({row["batch_size"] for row in summary})
    modes = sorted({r["regime"] for r in summary})
    fig = Figure(figsize=(9, 3.5*len(modes)+.6), layout="constrained")
    fig.suptitle(tag + "   /   Noise at a shared minimum", weight="bold", fontsize=14)
    axes = fig.subplots(len(modes), 2, squeeze=False)
    for (left, right), mode in zip(axes, modes):
        rows = sorted((row for row in summary if row["regime"] == mode), key=lambda row: row["batch_size"])

        def get(name):
            return np.array([r[name] for r in rows])

        def errors(name):
            return np.nan_to_num(get(name + "_sd"), nan=0.)

        m = get("batch_size")
        for key, label, c, marker in [("V_vote","Individual votes",RUST,"o"),
                                      ("V_mean","Mean labels",BLUE,"s")]:
            left.errorbar(m, get(key+"_avg"), yerr=errors(key), color=c, marker=marker,
                          markersize=5, lw=1.4, mfc="white", capsize=3, label=label)
        left.set_title(VOTE_NAMES[mode], loc="left", size=11, weight="bold")
        left.set_ylabel(r"Measured noise $V_m$")
        right.set_title("Vote noise minus mean-label noise", loc="left", size=11, weight="bold")
        right.plot(m, get("gap_predicted_avg"), color=GREY, label="Theory", lw=1.6)
        gap, err = get("gap_measured_avg"), errors("gap_measured")
        right.errorbar(m, gap, yerr=err, capsize=3, color=TEAL, ls="none",
                       mfc="white", mew=1.6, marker="o", label="Paired estimate")
        right.set_ylabel(r"Noise difference $\Delta V_m$")
        if (gap - err > 0).all() and (get("gap_predicted_avg")>0).all():
            right.set_yscale("log", base=2)
        for ax in (left, right):
            _vote_axis(ax)
            ax.set_xscale("log", base=2)
            ax.set_xticks(batch_sizes, [str(i) for i in batch_sizes])
            ax.set_xlim(.68, 100)
            ax.set_xlabel("Minibatch size")
            ax.legend(frameon=False, loc="upper right", fontsize=9)
    n = summary[0]["n_seeds"]
    fig.supxlabel(f"Mean and 1 SD across {n} paired seeds" if n > 1 else "One paired seed",
                  fontsize=9, color=GREY)
    _save_pair(fig, folder / "noise_gap.pdf")

    fig = Figure(figsize=(max(6.5,4.8*len(modes)+.5), 4.7), layout="constrained")
    fig.suptitle(tag + "   /   Within-image vote variation", fontsize=13, weight="bold")
    for mode, ax in zip(modes, fig.subplots(1, len(modes), squeeze=False)[0]):
        parts = [r for r in photos if r["regime"] == mode]
        x = np.array([r["local_predicted"] for r in parts])
        y = np.array([r["local_measured"] for r in parts])
        lim = max(1e-10, x.max(), y.max()) * 1.04
        ax.plot([0,lim], [0,lim], color=GREY, lw=1, ls="--", label="Equality")
        ax.scatter(x, y, alpha=.45, edgecolors="none", color=TEAL, s=12)
        ax.set(xlim=(-.025*lim,lim), ylim=(-.025*lim,lim), xlabel="Predicted within-image variance",
               ylabel="Sampled within-image variance")
        ax.set_title(VOTE_NAMES[mode], loc="left", size=11, weight="bold")
        _vote_axis(ax)
        ax.legend(frameon=False, fontsize=9)
    fig.supxlabel("Each point is one image and seed. Centred at the image mean gradient.",
                  fontsize=8, color=GREY, wrap=True)
    _save_pair(fig, folder / "per_image.pdf")


def plot_d3_results(summary, path, synthetic):
    sizes = [row["minibatch_size"] for row in summary]
    chart = Figure(figsize=(6.6, 4.4), layout="constrained")
    ax = chart.subplots()
    styles = [
        ("full", "Hidden weights + readout", "#AD4925", "s"),
        ("readout", "Readout only", "#006878", "o"),
    ]
    for scope, label, colour, marker in styles:
        predicted = [row[f"{scope}_predicted_gap_mean"] for row in summary]
        observed = [row[f"{scope}_gap_mean"] for row in summary]
        ax.plot(sizes, predicted, color=colour, label=label)
        ax.scatter(sizes, observed, marker=marker, facecolor="white", edgecolor=colour,
                   linewidth=1.6, s=44, zorder=3)

    if all(row["readout_gap_mean"] > 0 and row["full_gap_mean"] > 0 for row in summary):
        ax.set_yscale("log")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, labels=[str(m) for m in sizes])
    prefix = "Synthetic test   /   " if synthetic else ""
    ax.set(xlabel="Minibatch size", ylabel="Vote noise minus mean-label noise",
           title=prefix + "Parameter choice at a shared minimum")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    chart.supxlabel("Lines show predictions. Markers show measured means across seeds.", fontsize=9)
    _save_pair(chart, path)


def plot_e_results(path, regime, mean, sd, tau, n_seeds, synthetic):
    chart = Figure(figsize=(9.4, 4.1), layout="constrained")
    axes = chart.subplots(1, 2)
    chart.suptitle(("Synthetic test   /   " if synthetic else "") + f"E   /   SGD from the shared minimum   ·   {regime.capitalize()} fit",
                 fontsize=14, fontweight="bold")
    updates = np.arange(len(mean))
    for pair, (axis, title) in enumerate(zip(axes, ("Mean labels", "Individual votes"))):
        axis.set_title(title, loc="left", fontsize=11, fontweight="bold")
        axis.axvspan(tau, updates[-1], color="#f2f2ec")
        axis.axvline(tau, color="#7b858f", lw=0.9, ls=":")
        for schedule, (name, colour) in enumerate(zip(("Constant", "Linear decay"), ("#1e5982", "#be4e20"))):
            curve, error_band = mean[:, 2 * pair + schedule], sd[:, 2 * pair + schedule]
            if n_seeds > 1:
                axis.fill_between(updates, np.maximum(0, curve - error_band), curve + error_band,
                                  color=colour, lw=0, alpha=0.15)
            axis.plot(updates, curve, label=name, color=colour, lw=1.15, ls="-" if schedule == 0 else "--")
        if np.max(mean[:, 2 * pair:2 * pair + 2]) < 1e-20:
            axis.set_ylim(0, 1e-18)
            axis.text(.04, .62, "Below plotting resolution\n(mean excess < 10⁻²⁰)",
                      transform=axis.transAxes, color="#495763", fontsize=9)
        else:
            axis.set_ylim(bottom=0)
        axis.set_xlim(0, updates[-1])
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
        axis.set_xlabel("SGD updates")
        axis.grid(axis="y", lw=0.5, alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Excess mean-label loss")
    axes[0].legend(frameon=False, ncol=2, loc="upper left", fontsize=8)
    caption = f"Mean ± 1 SD across {n_seeds} paired seeds" if n_seeds > 1 else "One paired seed"
    chart.supxlabel(f"{caption}. Shaded interval shows the post-decay window. "
                  "Panels use separate vertical scales.", fontsize=8.5, color="#425363")
    _save_pair(chart, path)
