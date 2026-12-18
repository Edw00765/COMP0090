import argparse
import csv
import html
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime
from itertools import product
from pathlib import Path

from sgd_experiments.plotting_png import png_paths
from sgd_experiments.B import DEFAULT_CONFIG as B_CONFIG
from sgd_experiments.vote_runner import (
    EXTRA, TIME_FORMAT, VoteOptions, add_vote_options, run_stamp, run_votes,
)


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = {
    "A": ("task_a_fit",),
    "B": ("task_b_noise",),
    "C1": ("task_c_noise",),
    "C2": ("C2/task_c2_noise",),
    "D": ("task_d_noise", "task_d_noise_appendix", "task_d_per_image", "task_d_examples"),
    "D2": ("noise_gap", "per_image"),
    "D3": ("parameter_scope",),
    "E": ("E_exact", "E_imperfect"),
    "F": ("noise_gap", "per_image"),
    "G": ("noise_gap", "per_image"),
}
GROUPS = {
    "A": ("runge",), "B": ("exact_fit", "active_conflict", "paired_active_conflict"),
    "C1": ("centre", "edge"), "C2": ("inactive", "active"),
    "D": ("mean_labels", "individual_votes"), "D2": ("exact", "imperfect"),
    "D3": ("",), "E": ("exact", "imperfect"),
    "F": ("binary",), "G": ("softmax",),
}
# A, B and C1 follow B.py's settings; the vote experiments use 1, 4, 16 and 64.
STEPS = tuple(range(0, B_CONFIG["steps"] + 1, B_CONFIG["checkpoint_every"]))
BATCHES = (1, 4, 16, 64)
RUNGE_BATCHES = tuple(B_CONFIG["minibatch_sizes"])


def settings(folder, name="config.json"):
    if folder.name in EXTRA and name in ("config.json", "complete.json") and not (folder / name).is_file():
        folder = folder.parent
    return json.loads((folder / name).read_text(encoding="utf-8"))


def columns(task):
    if task == "E":
        return {"regime": "Fit", "condition": "Labels", "initial_noise_mean": "Initial noise",
                "constant_excess_mean": "Constant", "decay_excess_mean": "Decay",
                "change_decay_minus_constant_mean": "Decay − constant"}
    if task == "D3":
        return {"minibatch_size": "m", "readout_gap_mean": "Readout",
                "readout_predicted_gap_mean": "Predicted", "full_gap_mean": "Full head",
                "full_predicted_gap_mean": "Predicted full", "increase_gap_mean": "Increase"}
    if task in EXTRA:
        return {"regime": "Fit", "batch_size": "m", "V_mean_avg": "Mean noise",
                "V_vote_avg": "Vote noise", "gap_measured_avg": "Gap",
                "gap_predicted_avg": "Predicted gap", "gap_measured_sd": "Gap SD"}
    fields = {"step": "Step"} if task in ("A", "B") else {}
    suffix = "" if task == "C2" else "_mean"
    fields.update({"condition": "Condition", "minibatch_size": "m", "loss" + suffix: "Loss",
                   "full_gradient_norm" + suffix: "Grad norm", "measured_noise_mean": "Noise",
                   "measured_noise_std": "SD", "predicted_noise_mean": "Predicted"})
    return fields


def read_rows(folder, task):
    file = folder / ("C2/summary.csv" if task == "C2" else "summary.csv")
    with file.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if task in ("A", "B"):
        rows = [row for row in rows if row["task"] == task]
    return rows


def complete(folder, task):
    try:
        if not folder.is_dir():
            return False
        if task in EXTRA:
            cfg = settings(folder)
            done = settings(folder, "complete.json")
            if (done["run_finished"] is not True or done["synthetic"] is not False
                    or cfg["demo"] is not False or cfg["quick"] or task not in done["tasks"]
                    or cfg.get("task", task) != task or cfg.get("data_kind") == "SYNTHETIC"
                    or done.get("task", task) != task or cfg.get("source") == "SYNTHETIC"
                    or (folder / "SYNTHETIC_TEST_ONLY.txt").exists()
                    or (folder.parent / "SYNTHETIC_TEST_ONLY.txt").exists()):
                return False
        rows = read_rows(folder, task)
        if task == "E":
            wanted = set(product(GROUPS["E"], GROUPS["D"]))
            found = {(r["regime"], r["condition"]) for r in rows}
        else:
            steps = STEPS if task in ("A", "B") else (0,)
            batches = RUNGE_BATCHES if task in ("A", "B", "C1", "C2") else BATCHES
            wanted = set(product(GROUPS[task], batches, steps))
            found = {(r.get("condition", r.get("regime", "")),
                      int(r.get("minibatch_size", r.get("batch_size"))),
                      int(r["step"]) if task in ("A", "B") else 0) for r in rows}
        if wanted != found or len(rows) != len(wanted):
            return False
        numbers = set(columns(task)) - {"condition", "regime"}
        if any(int(r["n_seeds"]) < 1 or any(not math.isfinite(float(r[k])) for k in numbers)
               for r in rows):
            return False
        parameters(folder, task, rows)
        for stem in FIGURES[task]:
            files = images(folder, stem)
            for image in files:
                if image.is_file():
                    with image.open("rb") as stream:
                        if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                            return False
            if not all(p.is_file() for p in files):
                pdf = folder / (stem + ".pdf")
                with pdf.open("rb") as stream:
                    if stream.read(5) != b"%PDF-":
                        return False
                    stream.seek(max(0, pdf.stat().st_size - 1024))
                    if b"%%EOF" not in stream.read():
                        return False
        return True
    except (AttributeError, KeyError, OSError, TypeError, ValueError, csv.Error):
        return False


def images(folder, stem):
    return [folder / (stem + ".png")]


def figures(folder, task):
    for stem in FIGURES[task]:
        files = images(folder, stem)
        if not all(p.is_file() for p in files):
            files = png_paths(folder / (stem + ".pdf"))
        yield from files


def latest(task, checkpoints=False, parent=None):
    parent = RESULTS if parent is None else Path(parent)
    prefix = {"A": "b", "B": "b", "C1": "c", "C2": "c", "D": "d"}.get(task, task)
    candidates = list(parent.glob(f"{prefix}_run_*"))
    if task == "D":
        candidates.extend(parent.glob("d_N*_*"))
    if task in EXTRA:
        candidates.extend(parent.glob(f"*/{task}"))

    def stamp(folder):
        name = folder.parent.name if folder.name in EXTRA else folder.name
        match = re.search(r"\d{4}-?\d{2}-?\d{2}_\d{2}-?\d{2}-?\d{2}(?:_\d{6})?$", name)
        return re.sub(r"\D", "", match[0]) if match else ""

    for folder in sorted(candidates, key=stamp, reverse=True):
        if checkpoints:
            names = ["theta_star.pt"] + [f"step_{i:06d}.pt" for i in STEPS[:-1]]
            if not all((folder / "checkpoints" / f"seed_{s}" / name).is_file()
                       for s in range(5) for name in names):
                continue
        if complete(folder, task):
            return folder
    return None


def launch(script, *args):
    print(f"Running {Path(script).name} ...", flush=True)
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1")
    command = [sys.executable, "-u", script, *args]
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, encoding="utf-8", errors="replace") as job:
        tail = ""
        try:
            for line in job.stdout:
                tail = (tail + line)[-3500:]
                if line.strip().startswith(("[D]", "features:", "Running ", "Downloading ")):
                    print(line.strip(), flush=True)
        except KeyboardInterrupt:
            job.terminate()
            raise
        if job.wait():
            raise RuntimeError(f"{script} failed.\n{tail}")


def rerun_selected(tasks, *, output_dir=None, timestamp=None, **options):
    parent = Path(output_dir).resolve() if output_dir is not None else RESULTS
    stamp = run_stamp(timestamp) if timestamp is not None else datetime.now().strftime(TIME_FORMAT)
    selected = [task for task in EXTRA if task in tasks]
    if options and not selected:
        raise ValueError("Vote options require at least one of D2, D3, E, F or G.")
    votes = VoteOptions(**options) if selected else None
    if votes and votes.no_plots and tasks.difference(EXTRA):
        raise ValueError("--no-plots applies to D2, D3, E, F and G. Run these separately.")

    scripts = ROOT / "sgd_experiments"
    parent.mkdir(parents=True, exist_ok=True)
    ab = None
    if "C1" in tasks and not tasks.intersection(("A", "B")):
        ab = latest("B", checkpoints=True, parent=parent)
    need_ab = not tasks.isdisjoint(("A", "B")) or ("C1" in tasks and ab is None)
    parts = tasks.intersection(("C1", "C2"))
    paths = {t: parent / f"{t}_run_{stamp}" for t in selected}
    if need_ab:
        ab = parent / f"b_run_{stamp}"
        paths.update(A=ab, B=ab)
    if parts:
        folder = parent / f"c_run_{stamp}"
        paths.update(dict.fromkeys(parts, folder))
    if "D" in tasks:
        paths["D"] = parent / f"d_run_{stamp}"
    for target in set(paths.values()):
        if target.exists():
            raise FileExistsError(f"Output already exists: {target}")

    if need_ab:
        launch(scripts / "B.py", "--output-dir", ab)
    if parts:
        part = "both" if len(parts) == 2 else next(iter(parts))
        args = ["--ab-dir", ab] if "C1" in parts else []
        launch(scripts / "C.py", "--part", part, "--save-config", "--output-dir", folder, *args)
    if "D" in tasks:
        # 500 photos, as in the report (D.py alone defaults to a quick 30-photo run).
        launch(scripts / "D.py", "--output-dir", paths["D"], "--n-images", "500", "--hidden-width", "1000")
    if selected:
        run_votes(votes, {t: paths[t] for t in selected}, stamp)
    return paths


def run(experiments, rerun=False, *, output_dir=None, timestamp=None, **options):
    if isinstance(experiments, str):
        experiments = [experiments]
    tasks = {t.strip().upper() for t in experiments}
    if not tasks or tasks.difference(FIGURES):
        raise ValueError(f"Select one or more of {', '.join(FIGURES)}.")
    if not isinstance(rerun, bool):
        raise TypeError("RERUN must be True or False.")
    if rerun:
        paths = rerun_selected(tasks, output_dir=output_dir, timestamp=timestamp, **options)
    else:
        if options or timestamp is not None:
            raise ValueError("Set rerun=True to use experiment options or a timestamp.")
        paths = {t: latest(t, parent=output_dir) for t in tasks}
    results = {}
    for task in FIGURES:
        if task not in tasks:
            continue
        folder = paths[task]
        if folder is None:
            print(f"{task:>2}   No complete result found. Select {task} with RERUN = True.")
            continue
        if rerun and task not in EXTRA and not complete(folder, task):
            raise RuntimeError(f"Incomplete {task} output in {folder.name}")
        files = [] if options.get("no_plots") else list(figures(folder, task))
        results[task] = (folder, files)
        label = folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder
        print(f"{task:>2}   {label.as_posix()}   ({len(files)} PNG)")
    return results


def parameters(folder, task, rows):
    seeds = rows[0]["n_seeds"]
    if task in ("A", "B", "C1", "C2"):
        return f"{seeds} seeds · 1,000 draws per batch size"
    cfg = settings(folder)
    n = cfg["n_images"]
    if task == "D":
        return (f"{n} images · {seeds} seeds · {cfg['hidden_width']} hidden units · "
                f"{cfg['sgd_steps']:,} SGD steps · {cfg['num_minibatch']:,} draws")
    if task == "E":
        pilot = settings(folder, "pilot.json")
        start, end = pilot["observation_window_inclusive"]
        return (f"{n} images · {seeds} seeds · m = {pilot['batch_size']} · "
                f"{pilot['steps']:,} steps · initial rate {pilot['eta0']:.5g} · "
                f"decay ends at {pilot['tau']} · average over steps {start}–{end}")
    width = str(cfg["width"])
    if task == "D2":
        width += f" / {cfg['narrow_width']}"
    sample = f"{cfg['n_disputed']} split-vote images" if task == "F" else f"{n} images"
    if task == "G":
        sample += f" · smoothing {cfg['smoothing']}"
    return f"{sample} · {seeds} seeds · width {width} · {cfg['draws']:,} draws per batch size"


def show(results, task):
    from IPython.display import HTML, Image, Markdown, display

    if task not in results:
        return
    folder, files = results[task]
    rows = read_rows(folder, task)
    display(Markdown(parameters(folder, task, rows)))
    if task in ("A", "B"):
        rows = sorted((r for r in rows if r["minibatch_size"] == "16"),
                      key=lambda r: (int(r["step"]), r["condition"]))
    fields = columns(task)
    header = "".join(f"<th>{label}</th>" for label in fields.values())
    body = []
    for row in rows:
        cells = []
        for key in fields:
            if key in ("condition", "regime"):
                value = html.escape(row[key].replace("_", " "))
            else:
                value = f"{float(row[key]):.5g}"
            cells.append(f"<td>{value}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    display(HTML(f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table>"))
    for file in files:
        display(Image(data=file.read_bytes(), format="png", width=880))


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Load saved COMP0090 results or run selected experiments.",
        epilog="Vote options start a fresh run. With no --tasks they select D2, D3, E, F and G.",
        argument_default=argparse.SUPPRESS,
    )
    p.add_argument("--tasks", nargs="+", choices=tuple(FIGURES), help="Default: all experiments.")
    p.add_argument("--rerun", action="store_true", help="Run again instead of loading saved results.")
    p.add_argument("--output-dir", type=Path, help="Parent for new timestamped folders.")
    p.add_argument("--timestamp", help="Use YYYYMMDD_HHMMSS_ffffff for a fresh run.")
    group = p.add_argument_group("D2, D3, E, F and G")
    add_vote_options(group)
    args = vars(p.parse_args(argv))
    tasks = args.pop("tasks", None)
    rerun = args.pop("rerun", False)
    # Only D2-G options imply those tasks and a rerun; --output-dir and --timestamp do not.
    vote_args = {k: v for k, v in args.items() if k not in ("output_dir", "timestamp")}
    if tasks is None:
        tasks = EXTRA if vote_args else tuple(FIGURES)
    try:
        return run(tasks, rerun=rerun or bool(vote_args), **args)
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
