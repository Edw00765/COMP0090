import argparse
import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
CACHE_NAME = "cifar10h_real500.npz"
TIME_FORMAT = "%Y%m%d_%H%M%S_%f"
EXTRA = ("D2", "D3", "E", "F", "G")


def bundled_cache():
    for folder in (HERE, HERE.parent):
        cache = folder / CACHE_NAME
        if cache.is_file():
            return cache
    return None


def run_stamp(text):
    try:
        stamp = datetime.strptime(text, TIME_FORMAT).strftime(TIME_FORMAT)
    except ValueError:
        raise ValueError("Use YYYYMMDD_HHMMSS_ffffff for the timestamp.") from None
    if text != stamp:
        raise ValueError("Use YYYYMMDD_HHMMSS_ffffff for the timestamp.")
    return stamp


def checkpoint_run(folder):
    folder = folder.resolve()
    if not (folder / "config.json").is_file() and folder.name in EXTRA:
        folder = folder.parent
    settings = json.loads((folder / "config.json").read_text(encoding="utf8"))
    if (folder / "checkpoints").is_dir():
        return folder, settings

    owner = settings.get("checkpoint_task")
    if owner in EXTRA and settings.get("timestamp"):
        stamp = run_stamp(settings["timestamp"])
        shared = folder.parent / f"{owner}_run_{stamp}"
        if (shared / "checkpoints").is_dir():
            return shared, settings
        if (shared / "checkpoint_index.csv").is_file():
            raise FileNotFoundError(
                "The bundled results include only the checkpoint index. "
                "Run D2.py first, then use --reuse with the new D2 folder."
            )
        raise FileNotFoundError(f"Missing shared checkpoint folder: {shared / 'checkpoints'}")
    raise FileNotFoundError(f"No checkpoints in {folder}")


@dataclass
class VoteOptions:
    cache: Path | None = None
    demo: bool = False
    reuse: Path | None = None
    quick: bool = False
    n_images: int | None = None
    width: int | None = None
    narrow_width: int | None = None
    seeds: list[int] | None = None
    selection_seed: int | None = None
    draws: int | None = None
    image_draws: int | None = None
    smoothing: float = 0.1
    steps: int | None = None
    tau: int | None = None
    eta: float | None = None
    no_plots: bool = False

    def __post_init__(self):
        if sum((self.cache is not None, self.demo, self.reuse is not None)) > 1:
            raise ValueError("Choose only one of --cache, --demo and --reuse.")
        if self.reuse is not None:
            keys = ("n_images", "seeds", "selection_seed", "width", "narrow_width")
            if any(getattr(self, key) is not None for key in keys):
                raise ValueError("--reuse preserves the original images, seeds and widths.")
            self.reuse, original = checkpoint_run(Path(self.reuse))
            for key in (*keys, "demo"):
                setattr(self, key, original[key])
        elif self.cache is not None:
            cache = Path(self.cache).expanduser()
            if cache == Path(CACHE_NAME) and not cache.is_file():
                cache = bundled_cache() or cache
            self.cache = cache.resolve()
        elif not self.demo and (self.n_images is None or self.n_images <= 500):
            self.cache = bundled_cache()

        if self.n_images is None:
            self.n_images = 30 if self.quick else 500
        if self.seeds is None:
            self.seeds = list(range(2 if self.quick else 5))
        if self.selection_seed is None:
            self.selection_seed = 0
        if self.draws is None:
            self.draws = 256 if self.quick else 2000
        if self.image_draws is None:
            self.image_draws = 256 if self.quick else 2048
        n = self.n_images
        if self.width is None:
            self.width = max(64, 32 * ((5 * n + 127) // 128))
        if self.narrow_width is None:
            self.narrow_width = min(64, max(2, n // 4))
        if n < 6 or self.width + 1 < n or not 1 <= self.narrow_width < n - 1:
            raise ValueError("Use N >= 6, width + 1 >= N and 1 <= narrow width < N - 1.")
        if (not self.seeds or len(set(self.seeds)) != len(self.seeds)
                or min(*self.seeds, self.selection_seed) < 0):
            raise ValueError("Seeds must be distinct and nonnegative.")
        if self.draws < 2 or self.image_draws < 1 or not 0 < self.smoothing < 1:
            raise ValueError("Use draws >= 2, image draws >= 1 and 0 < smoothing < 1.")


@contextmanager
def single_threaded():
    names = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
    previous = {k: os.environ.get(k) for k in names}
    try:
        for k in names:
            os.environ[k] = "1"
        import numpy
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            yield
        else:
            with threadpool_limits(limits=1, user_api="blas"):
                yield
    finally:
        for k, value in previous.items():
            if value is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = value


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding="utf-8")


def read_checkpoint(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].item() if data[k].ndim == 0 else data[k] for k in data.files}


def inputs(a):
    from . import D2

    if a.demo:
        print("SYNTHETIC TEST ONLY. No CIFAR-10H results.", flush=True)
        x, counts, ids, source = D2.synthetic(a.n_images)
    else:
        x, counts, ids, source = D2.load_cache(a.cache)
    ix = D2.choose(counts, a.n_images, a.selection_seed)
    X, centre = D2.normalise(x[ix])
    return X, centre, counts[ix], ids[ix], source


def _states(a, cp, regimes):
    import numpy as np
    from . import D2, vote_noise as noise

    if a.reuse:
        source = str(a.reuse.resolve())
    else:
        X, centre, counts, ids, source = inputs(a)
    meta = []
    for seed in a.seeds:
        for regime in regimes:
            name = f"{regime}_seed{seed}.npz"
            if a.reuse:
                ref = a.reuse / "checkpoints" / name
                if not ref.is_file():
                    raise FileNotFoundError(f"Missing {ref}. For D2 or E reuse a run with both regimes.")
                values = read_checkpoint(ref)
                if (values["seed"] != seed or values["regime"] != regime
                        or bool(values["synthetic"]) != a.demo or len(values["ids"]) != a.n_images):
                    raise ValueError(f"Inconsistent checkpoint {ref}")
                X, centre, counts, ids, W, Z = (values[k] for k in ("X","centre","counts","ids","W","Z"))
                state = values
            else:
                width = a.width if regime == "exact" else a.narrow_width
                Z, W = D2.design(X, width, seed)
                state = D2.prepare(Z, counts, ids, regime=regime)
                state.update(seed=seed, X=X, centre=centre, W=W, synthetic=a.demo)
            file = cp / name
            np.savez_compressed(file, **state)
            replay = read_checkpoint(file)
            np.testing.assert_array_equal(replay["theta"], state["theta"])
            np.testing.assert_allclose(replay["Z"] @ replay["theta"], replay["prediction"][:,0],
                                       atol=1e-11, rtol=1e-11)
            print(f"{regime:9s} seed={seed}   rank={state['rank']}/{len(X)}   "
                  f"max residual={state['max_residual']:.3g}   "
                  f"gradient norm={state['full_gradient_norm']:.3g}", flush=True)
            meta.append(dict(regime=regime, seed=seed, file=name,
                             sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                             rank=state["rank"], smallest_singular_value=state["smallest_singular_value"],
                             max_residual=state["max_residual"], full_gradient_norm=state["full_gradient_norm"]))
    noise.write_rows(cp / "index.csv", meta)
    p = counts[:, 3] / counts.sum(1)
    noise.write_rows(cp.parent / "subset.csv", [
        dict(image_id=int(idx), votes=int(c.sum()), p_cat=float(prob),
             **{f"class_{j}":int(v) for j, v in enumerate(c)})
        for idx, c, prob in zip(ids, counts, p)])
    return dict(source=source, n_no_cat=int((p == 0).sum()), n_all_cat=int((p == 1).sum()),
                n_disputed=int(((p > 0) & (p < 1)).sum()), n_records=int(counts.sum()))


def run_tasks(a, folders, cp, regimes):
    import numpy as np
    from . import vote_noise as noise

    def checkpoints(which):
        for seed in a.seeds:
            for regime in which:
                yield read_checkpoint(cp / f"{regime}_seed{seed}.npz")

    plots = not a.no_plots
    for task, folder in folders.items():
        print(f"Running {task} ...", flush=True)
        if task == "E":
            from . import E

            E.run(checkpoints(regimes), folder, quick=a.quick, plots=plots, steps=a.steps,
                  eta=a.eta, tau=a.tau, synthetic=a.demo)
        elif task == "D3":
            from . import D3

            D3.run(checkpoints(["exact"]), folder, draws=a.draws, plots=plots, synthetic=a.demo)
        else:
            if task == "F":
                from .F import prepare
            elif task == "G":
                from .G import prepare

            rows, photos = [], []
            for s in checkpoints(regimes if task == "D2" else ["exact"]):
                if task in ("F", "G"):
                    fit = prepare(s["Z"], s["counts"], s["ids"], smoothing=a.smoothing)
                    fit.update(seed=s["seed"], regime="binary" if task == "F" else "softmax")
                    np.savez_compressed(folder / f"readout_seed{s['seed']}.npz", **fit)
                    s = fit
                records, images = noise.measure(s, a.draws, a.image_draws)
                rows.extend(records)
                photos.extend(images)
            summary = noise.save(folder, rows, photos, plots=plots, synthetic=a.demo)
            for row in summary:
                if row["batch_size"] == 16:
                    print(f"  {row['regime']} m=16  gap={row['gap_measured_avg']:.6g}  "
                          f"prediction={row['gap_predicted_avg']:.6g}", flush=True)


@single_threaded()
def run_votes(a, targets, stamp):
    import numpy as np
    from . import vote_noise as noise

    selected = list(targets)
    owner = next((task for task in selected if task in ("D2", "E")), selected[0])
    regimes = ["exact", "imperfect"] if owner in ("D2", "E") else ["exact"]
    parent = targets[owner].parent
    parent.mkdir(parents=True, exist_ok=True)
    for target in targets.values():
        if target.exists():
            raise FileExistsError(f"Output already exists: {target}")
    with TemporaryDirectory(dir=parent, prefix=".pending_") as tmp:
        folders = {task: Path(tmp) / task for task in selected}
        for folder in folders.values():
            folder.mkdir()
        cp = folders[owner] / "checkpoints"
        cp.mkdir()
        desc = _states(a, cp, regimes)
        print(f"Selected {a.n_images} images, {desc['n_disputed']} disputed, {desc['n_records']} records.")

        settings = {
            **vars(a), **desc, "tasks": selected, "timestamp": stamp, "checkpoint_task": owner,
            "batch_sizes": noise.BATCHES, "numpy_version": np.__version__,
            "data_kind": "SYNTHETIC" if a.demo else "INPUT CACHE",
        }
        for task, folder in folders.items():
            _json(folder / "config.json", {**settings, "task": task, "output_dir": str(targets[task])})
            if a.demo:
                (folder / "SYNTHETIC_TEST_ONLY.txt").write_text(
                    "Random inputs and votes. Do not report these as CIFAR-10H results.\n", encoding="utf8")

        run_tasks(a, folders, cp, regimes)
        for task, folder in folders.items():
            _json(folder / "complete.json", {
                "task": task, "tasks": selected, "timestamp": stamp,
                "synthetic": a.demo, "run_finished": True,
            })
        for task, folder in folders.items():
            folder.rename(targets[task])


def add_vote_options(group, task=None):
    data = group.add_mutually_exclusive_group()
    data.add_argument("--cache", type=Path, help="Use a .npz or .pt file with features and vote counts.")
    data.add_argument("--demo", action="store_true", help="Use synthetic data for testing only.")
    data.add_argument("--reuse", type=Path, help="Use frozen checkpoints from a previous run.")
    group.add_argument("--quick", action="store_true", help="Use smaller defaults for a quick test.")
    group.add_argument("--n-images", type=int, help="Number of images to sample (default 500).")
    group.add_argument("--width", type=int, help="Number of hidden units for the exact fit.")
    if task in (None, "D2", "E"):
        group.add_argument("--narrow-width", type=int, help="Number of hidden units for the imperfect fit.")
    group.add_argument("--seeds", nargs="+", type=int, help="Model seeds (default 0 1 2 3 4).")
    group.add_argument("--selection-seed", type=int, help="Image selection seed.")
    if task != "E":
        group.add_argument("--draws", type=int, help="Minibatch draws per batch size.")
    if task in (None, "D2", "F", "G"):
        group.add_argument("--image-draws", type=int, help="Draws per image.")
    if task in (None, "G"):
        group.add_argument("--smoothing", type=float, help="Label smoothing for G.")
    if task in (None, "E"):
        group.add_argument("--steps", type=int, help="E update budget.")
        group.add_argument("--tau", type=int, help="E updates until decay ends.")
        group.add_argument("--eta", type=float, help="Optional override for E's pilot rate.")
    group.add_argument("--no-plots", action="store_true", help="Save data without figures.")


def standalone(task, argv=None):
    parser = argparse.ArgumentParser(
        description=f"Run experiment {task} on CIFAR-10H and save a new set of results.",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--output-dir", type=Path,
                        help=f"Exact new folder. Default: results/{task}_run_<timestamp>.")
    parser.add_argument("--timestamp", help="Use a timestamp in YYYYMMDD_HHMMSS_ffffff format.")
    add_vote_options(parser, task)
    args = vars(parser.parse_args(argv))
    try:
        stamp = run_stamp(args.pop("timestamp")) if "timestamp" in args else datetime.now().strftime(TIME_FORMAT)
        folder = args.pop("output_dir", RESULTS / f"{task}_run_{stamp}").expanduser().resolve()
        run_votes(VoteOptions(**args), {task: folder}, stamp)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"{task} results saved in {folder}")
    return folder
