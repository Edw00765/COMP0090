"""
Experiment D. Real images and human votes (CIFAR-10H): is SGD noise at a shared minimum
predicted by p(1-p) * ||J||^2?
We train a ReLU head on frozen ResNet-18 features and use least squares
to fit the proportion of cat votes for each image exactly.
We compare individual votes and mean labels at the shared minimum
and check whether the measured noise agrees with the Jacobian prediction.
"""

import argparse
import json
import math
import sys
import urllib.request
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sgd_experiments.core_model import (
    estimate_noise,
    half_squared_loss,
    per_example_gradients,
    prediction_jacobian,
    trainable_parameters,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
# Saved once and shared with experiment H.
FEATURES_FILE = DATA_DIR / "cifar10h_resnet18_features.pt"
COUNTS_URL = "https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/cifar10h-counts.npy"
CAT = 3  # CIFAR-10 class index for "cat"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SAMPLING_SEED_OFFSET = 5_000_000  # separate random draws from B (3M) and C (4M)

# Experiment settings; edit these values or pass a complete dictionary to run().
DEFAULT_CONFIG = {
    "seeds": (0, 1, 2, 3, 4),
    "selection_seed": 0,           # which photos are picked (fixed across seeds)
    "n_images": 30,                # N; start with 30, then 500
    "ambiguous_fraction": 0.5,     # share of photos with 0 < p < 1
    "p_bins": 5,                   # split photos are spread evenly over this many p ranges
    "hidden_width": 64,            # must be >= N so the last-layer solve can be exact
    "sgd_steps": 20000,            # SGD on p_i; long enough that it reaches the fit and the solve only polishes
    "sgd_learning_rate": 0.01,
    "sgd_batch_size": 16,
    "minibatch_sizes": (1, 4, 16, 64),
    "num_minibatch": 4096,
    "chunk_size": 256,
    "full_check_max_images": 50,   # also run the slow per-record version when N is at most this
    "max_residual_tol": 1e-8,
    "gradient_norm_tol": 1e-8,
    "mc_tolerance": 4.0,           # measured must be within this many Monte Carlo errors of predicted
}


# Stop early with a clear message if a setting makes no sense.
def validate_config(config: dict) -> None:
    unknown = config.keys() - DEFAULT_CONFIG.keys()
    if unknown:
        raise ValueError(f"Unknown configuration settings: {', '.join(sorted(unknown))}")
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("Provide at least one seed, without duplicates.")
    if config["n_images"] < 2 or not 0 <= config["ambiguous_fraction"] <= 1 or config["p_bins"] < 1:
        raise ValueError("Need at least two images, an ambiguous fraction in [0, 1] and at least one bin.")
    if config["hidden_width"] < config["n_images"]:
        raise ValueError("hidden_width must be at least n_images, or the exact fit is impossible.")
    if min(config["sgd_steps"], config["sgd_batch_size"]) < 0 or config["sgd_learning_rate"] <= 0:
        raise ValueError("SGD settings must be nonnegative with a positive learning rate.")
    if config["num_minibatch"] < 2 or not config["minibatch_sizes"] or min(config["minibatch_sizes"]) < 1:
        raise ValueError("Need positive measurement batch sizes and at least two draws.")


# A quick quality check on the features: a least-squares linear classifier for all 10 classes,
# trained on the first 8,000 photos and tested on the last 2,000. Good features score about 85%.
def linear_probe_accuracy(features: torch.Tensor, labels: torch.Tensor) -> float:
    x = features.double()
    x = (x - x[:8000].mean(0)) / (x[:8000].std(0) + 1e-8)
    x = torch.cat([x, torch.ones(len(x), 1, dtype=x.dtype)], dim=1)
    targets = nn.functional.one_hot(labels, 10).double()
    train = x[:8000]
    weights = torch.linalg.solve(train.T @ train + 10.0 * torch.eye(x.shape[1], dtype=x.dtype),
                                 train.T @ targets[:8000])
    return (x[8000:] @ weights).argmax(1).eq(labels[8000:]).double().mean().item()


# Turn all 10,000 CIFAR-10 test photos into 512 numbers each with a frozen ImageNet ResNet-18,
# and save them with the CIFAR-10H vote counts. Done once; experiment H reuses the same file.
def build_feature_file(path: Path = FEATURES_FILE) -> dict:
    from torchvision import datasets, models, transforms

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    counts_path = DATA_DIR / "cifar10h-counts.npy"
    if not counts_path.is_file():
        print("Downloading CIFAR-10H vote counts...", flush=True)
        urllib.request.urlretrieve(COUNTS_URL, counts_path)
    counts = torch.from_numpy(np.load(counts_path, allow_pickle=False))

    # ResNet-18 was trained on 224x224 ImageNet photos. Resize the 32x32 photo straight to 224x224
    # (no crop, so no edges are lost) and use ImageNet's colour normalisation, or the features are poor.
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224), antialias=True),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    test_set = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=preprocess)
    labels = torch.tensor(test_set.targets)

    # The vote file must be in the same photo order as torchvision's test set.
    if counts.shape != (len(labels), 10):
        raise ValueError(f"Expected vote counts of shape ({len(labels)}, 10), got {tuple(counts.shape)}.")
    agreement = counts.argmax(1).eq(labels).double().mean().item()
    if agreement < 0.9:
        raise ValueError(f"Votes and CIFAR-10 labels agree on only {agreement:.1%} of photos: wrong order?")

    network = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    network.fc = nn.Identity()  # drop the ImageNet classifier: keep the 512 penultimate numbers
    network.eval()
    loader = torch.utils.data.DataLoader(test_set, batch_size=200, shuffle=False)
    chunks = []
    with torch.no_grad():
        for batch, (images, _) in enumerate(loader, start=1):
            chunks.append(network(images))
            if batch % 10 == 0:
                print(f"  features: {batch * 200}/{len(test_set)} photos", flush=True)
    features = torch.cat(chunks)

    accuracy = linear_probe_accuracy(features, labels)
    print(f"Vote/label agreement {agreement:.1%}; 10-class linear probe accuracy {accuracy:.1%}", flush=True)
    if accuracy < 0.75:
        warnings.warn(f"Linear probe accuracy is only {accuracy:.1%}; check the preprocessing.")

    data = {
        "features": features,          # (10000, 512) float32
        "labels": labels,              # (10000,) official CIFAR-10 labels
        "counts": counts,              # (10000, 10) CIFAR-10H votes per class
        "label_agreement": agreement,
        "linear_probe_accuracy": accuracy,
        "preprocessing": "Resize 32->224 (bilinear, no crop), ImageNet mean/std; ResNet18 IMAGENET1K_V1, fc removed",
    }
    torch.save(data, path)
    print(f"Saved features to {path}", flush=True)
    return data


# Load the saved features, or build them the first time.
def load_features(path: Path = FEATURES_FILE) -> dict:
    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=True)
    return build_feature_file(path)


# Pick N photos: a share of split-vote photos spread evenly over p (not only p ~ 0.02),
# and the rest unanimous, half "nobody said cat" (p = 0) and half "everyone said cat" (p = 1).
def select_images(p: np.ndarray, config: dict) -> np.ndarray:
    rng = np.random.default_rng(config["selection_seed"])
    n_ambiguous = round(config["n_images"] * config["ambiguous_fraction"])
    edges = np.linspace(0, 1, config["p_bins"] + 1)
    ambiguous = np.flatnonzero((p > 0) & (p < 1))
    bins = [rng.permutation(ambiguous[(p[ambiguous] >= lo) & (p[ambiguous] < hi)])
            for lo, hi in zip(edges, edges[1:])]

    quotas = [n_ambiguous // len(bins) + (k < n_ambiguous % len(bins)) for k in range(len(bins))]
    chosen = [b[:q] for b, q in zip(bins, quotas)]
    shortfall = n_ambiguous - sum(len(c) for c in chosen)
    if shortfall:
        # A bin ran out (the middle of the p range is rare): top up from what's left in the other bins.
        leftovers = rng.permutation(np.concatenate([b[q:] for b, q in zip(bins, quotas)]))
        if len(leftovers) < shortfall:
            raise ValueError(f"Only {len(ambiguous)} split-vote photos exist; lower n_images.")
        warnings.warn(f"{shortfall} split-vote photos taken from other p ranges (a bin ran short).")
        chosen.append(leftovers[:shortfall])

    n_unanimous = config["n_images"] - n_ambiguous
    all_cat = rng.choice(np.flatnonzero(p == 1), n_unanimous // 2, replace=False)
    no_cat = rng.choice(np.flatnonzero(p == 0), n_unanimous - n_unanimous // 2, replace=False)
    return np.sort(np.concatenate([*chosen, all_cat, no_cat]))


# The trainable head: 512 features -> one hidden ReLU layer -> one number ("how cat-like"), in float64.
def make_head(width: int, seed: int) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(512, width), nn.ReLU(), nn.Linear(width, 1)).to(torch.float64)


# Put the head at the shared minimum. First train the whole head with ordinary minibatch SGD on p_i,
# so the hidden layer is a trained one. Then hold the hidden layer fixed and find the SMALLEST CHANGE to the
# last layer (least squares) that makes every output equal p_i exactly. Hidden width >= N makes that possible.
# Also logs the last layer's size before and after the solve: if the solve made the weights much bigger,
# the noise would be bigger for a fake reason (a larger Jacobian), not because of the votes.
def fit_head(head: nn.Sequential, x: torch.Tensor, p: torch.Tensor, config: dict, seed: int) -> dict:
    optimizer = torch.optim.SGD(trainable_parameters(head), lr=config["sgd_learning_rate"])
    generator = torch.Generator().manual_seed(seed + 1_000_000)
    for step in range(config["sgd_steps"]):
        indices = torch.randint(len(x), (config["sgd_batch_size"],), generator=generator)
        optimizer.zero_grad(set_to_none=True)
        loss = half_squared_loss(head(x[indices]), p[indices])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite SGD loss at seed {seed}, step {step}; lower the learning rate.")
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        sgd_loss = half_squared_loss(head(x), p).item()
        before = torch.cat([head[2].weight.flatten(), head[2].bias])
        hidden = head[1](head[0](x))
        design = torch.cat([hidden, torch.ones(len(x), 1, dtype=x.dtype)], dim=1)
        correction = torch.linalg.lstsq(design, p - head(x), driver="gelsd").solution  # smallest change
        head[2].weight.add_(correction[:-1].T)
        head[2].bias.add_(correction[-1])
        after = torch.cat([head[2].weight.flatten(), head[2].bias])
    fit = {"sgd_loss": sgd_loss, "last_layer_norm_before": before.norm().item(),
           "last_layer_norm_after": after.norm().item(), "last_layer_change": (after - before).norm().item()}
    print(f"  seed {seed}: SGD loss {sgd_loss:.2e}; last-layer weight size {fit['last_layer_norm_before']:.4f} "
          f"-> {fit['last_layer_norm_after']:.4f} (change {fit['last_layer_change']:.2e})", flush=True)
    if fit["last_layer_change"] > 0.01 * fit["last_layer_norm_before"]:
        warnings.warn(f"Seed {seed}: the exact solve changed the last layer by more than 1%; "
                      "train longer (sgd_steps) so the noise is measured at SGD's own minimum.")
    return fit


# Rewrite each photo's Jacobian (hundreds of thousands of numbers) as N numbers, keeping every
# length and every angle between photos. The noise depends only on those, so this is exact, and it
# keeps the per-record table small enough for estimate_noise (records x N instead of records x parameters).
def compact_jacobian(jacobian: torch.Tensor) -> torch.Tensor:
    gram = jacobian @ jacobian.T  # all lengths and angles: gram[a, b] = J_a . J_b
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    compact = eigenvectors * eigenvalues.clamp(min=0).sqrt()
    error = (compact @ compact.T - gram).abs().max().item()
    if error > 1e-9 * gram.abs().max().item():
        raise ValueError(f"Compact Jacobian does not reproduce lengths and angles (error {error:.2e}).")
    return compact


# One record per vote. Individual votes: target 1 for each cat vote, 0 otherwise.
# Mean labels: the SAME records, but every target for photo i is p_i. This keeps each photo's sampling weight.
def make_records(cat_votes: torch.Tensor, votes: torch.Tensor, p: torch.Tensor):
    image_of_record = torch.repeat_interleave(torch.arange(len(votes)), votes)
    vote_targets = torch.cat([
        torch.cat([torch.ones(c), torch.zeros(v - c)]) for c, v in zip(cat_votes.tolist(), votes.tolist())
    ]).to(torch.float64).reshape(-1, 1)
    return image_of_record, {"individual_votes": vote_targets, "mean_labels": p[image_of_record]}


# For one seed: fit the head, then for both conditions measure the noise with estimate_noise and
# compare it with the prediction V_m = (1/(m R)) sum_i v_i * d_i * ||J_i||^2,
# where d_i = p_i(1 - p_i) for individual votes and 0 for mean labels.
def measure_seed(x, p, votes, cat_votes, image_ids, config, seed):
    n_images = len(x)
    head = make_head(config["hidden_width"], seed)
    fit = fit_head(head, x, p, config, seed)
    with torch.no_grad():
        predictions = head(x)
    max_residual = (predictions - p).abs().max().item()
    if max_residual > config["max_residual_tol"]:
        raise ValueError(f"Seed {seed}: the head does not fit p exactly (max residual {max_residual:.2e}).")

    # One Jacobian per photo, over ALL head parameters (both layers).
    jacobian = prediction_jacobian(head, x)
    n_parameters = jacobian.shape[1]
    sensitivity = jacobian.square().sum(dim=1)  # ||J_i||^2
    compact = compact_jacobian(jacobian)
    full_check = n_images <= config["full_check_max_images"]
    if not full_check:
        del jacobian  # large at N = 500; only the full check needs it

    image_of_record, targets = make_records(cat_votes, votes, p)
    disagreement = {"individual_votes": (p * (1 - p)).squeeze(1), "mean_labels": torch.zeros(n_images, dtype=p.dtype)}
    n_records = len(image_of_record)
    sampling_seed = SAMPLING_SEED_OFFSET + seed
    rows, image_rows = [], []

    for condition, y in targets.items():
        # Every vote on photo i has gradient (prediction_i - y) * J_i, so build the records from J_i.
        residual = predictions[image_of_record] - y
        gradients = residual * compact[image_of_record]
        full_gradient = gradients.mean(dim=0)
        full_gradient_norm = full_gradient.norm().item()
        loss = 0.5 * residual.square().mean().item()
        if full_gradient_norm > config["gradient_norm_tol"]:
            raise ValueError(f"Seed {seed}, {condition}: full gradient norm {full_gradient_norm:.2e} is not ~0.")

        estimates = estimate_noise(gradients, config["minibatch_sizes"], config["num_minibatch"],
                                   sampling_seed, config["chunk_size"])
        single_draw = ((votes * disagreement[condition] * sensitivity).sum() / n_records).item()

        if full_check:
            # Slow reference: autograd on every record separately, then the same random draws.
            full = per_example_gradients(head, x[image_of_record], y)
            shortcut = residual * jacobian[image_of_record]
            # Compare on the Jacobian's scale: mean-label gradients are ~1e-14 (rounding), so a relative test is meaningless.
            if (full - shortcut).abs().max().item() > 1e-10 * jacobian.abs().max().item():
                raise ValueError(f"Seed {seed}, {condition}: per-record gradients differ from residual x J.")
            reference = estimate_noise(full, config["minibatch_sizes"], config["num_minibatch"],
                                       sampling_seed, config["chunk_size"])
            for fast, slow in zip(estimates, reference, strict=True):
                if not math.isclose(fast["measured_noise"], slow["measured_noise"], rel_tol=1e-8, abs_tol=1e-20):
                    raise ValueError(f"Seed {seed}, {condition}, m={fast['minibatch_size']}: "
                                     "per-photo and per-record versions disagree.")

        for estimate in estimates:
            m = estimate["minibatch_size"]
            predicted = single_draw / m
            if condition == "individual_votes":
                # Exact identity at an exact fit: formula == estimate_noise's own covariance value.
                if not math.isclose(predicted, estimate["predicted_noise"], rel_tol=1e-8):
                    raise ValueError(f"Seed {seed}, m={m}: formula and covariance prediction disagree.")
            se = estimate["mc_standard_error"]
            rows.append({
                "task": "D", "condition": condition, "seed": seed, "sampling_seed": sampling_seed,
                "n_images": n_images, "n_records": n_records, "hidden_width": config["hidden_width"],
                "n_parameters": n_parameters, **fit, "max_residual": max_residual,
                "loss": loss, "full_gradient_norm": full_gradient_norm, "minibatch_size": m,
                "num_minibatch": estimate["num_minibatch"], "measured_noise": estimate["measured_noise"],
                "predicted_noise": predicted, "covariance_noise": estimate["predicted_noise"],
                "mc_standard_error": se,
                # How many Monte Carlo errors measured is from predicted. Only meaningful for individual votes:
                # for mean labels both noise and error are rounding-level (~1e-28).
                "z_score": (estimate["measured_noise"] - predicted) / se
                           if condition == "individual_votes" and se > 0 else float("nan"),
                "full_check": full_check,
            })

        if condition == "individual_votes":
            # Per photo: the average squared distance of its votes' gradients from the full gradient,
            # i.e. its noise contribution per vote, against the prediction p(1-p)||J||^2.
            spread = (gradients - full_gradient).square().sum(dim=1)
            per_vote = torch.zeros(n_images, dtype=spread.dtype).index_add_(0, image_of_record, spread) / votes
            for i in range(n_images):
                image_rows.append({
                    "seed": seed, "cifar_index": int(image_ids[i]), "p": p[i, 0].item(),
                    "votes": int(votes[i]), "jacobian_sq_norm": sensitivity[i].item(),
                    "predicted_contribution": (disagreement[condition][i] * sensitivity[i]).item(),
                    "measured_contribution": per_vote[i].item(),
                })

    # Sanity checks across conditions.
    votes_rows = {r["minibatch_size"]: r for r in rows if r["condition"] == "individual_votes"}
    for row in rows:
        if row["condition"] == "mean_labels" and row["measured_noise"] > 1e-12 * votes_rows[row["minibatch_size"]]["measured_noise"]:
            raise ValueError(f"Seed {seed}, m={row['minibatch_size']}: mean-label noise is not ~0.")
        if row["condition"] == "individual_votes" and abs(row["z_score"]) > config["mc_tolerance"]:
            raise ValueError(f"Seed {seed}, m={row['minibatch_size']}: measured is {row['z_score']:.1f} "
                             "Monte Carlo errors from predicted.")
    return rows, image_rows


# Average over seeds (mean and SD) for each condition and batch size.
def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = ["loss", "max_residual", "full_gradient_norm", "measured_noise", "predicted_noise",
               "covariance_noise", "mc_standard_error", "z_score"]
    groups = frame.groupby(["task", "condition", "minibatch_size"])
    summary = groups[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "n_seeds", groups["seed"].nunique())
    return summary.reset_index()


# Run the whole experiment and write CSVs, config and plots to a new folder.
def run(config: dict, output_dir: Path, make_plots: bool = True) -> pd.DataFrame:
    validate_config(config)
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists. Choose a new --output-dir.")

    data = load_features()
    counts = data["counts"]
    votes_all = counts.sum(dim=1)
    p_all = (counts[:, CAT].double() / votes_all).numpy()  # float64: float32 would be off by ~1e-8
    image_ids = select_images(p_all, config)
    print(f"[D] {len(image_ids)} photos: {int(((p_all[image_ids] > 0) & (p_all[image_ids] < 1)).sum())} split, "
          f"{int((p_all[image_ids] == 1).sum())} all-cat, {int((p_all[image_ids] == 0).sum())} no-cat", flush=True)

    torch.use_deterministic_algorithms(True)
    x = data["features"][image_ids].to(torch.float64)
    votes = votes_all[image_ids]
    cat_votes = counts[image_ids, CAT]
    p = (cat_votes.double() / votes).reshape(-1, 1)

    rows, image_rows = [], []
    for seed in config["seeds"]:
        print(f"[D] Measuring seed {seed}...", flush=True)
        seed_rows, seed_image_rows = measure_seed(x, p, votes, cat_votes, image_ids, config, seed)
        rows.extend(seed_rows)
        image_rows.extend(seed_image_rows)

    frame = pd.DataFrame(rows)
    per_image = pd.DataFrame(image_rows)
    summary = summarize(frame)
    output_dir.mkdir(parents=True)
    frame.to_csv(output_dir / "per_seed.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    per_image.to_csv(output_dir / "per_image.csv", index=False)
    settings = dict(config, sampling_seed_offset=SAMPLING_SEED_OFFSET, features_file=str(FEATURES_FILE),
                    preprocessing=data["preprocessing"], linear_probe_accuracy=data["linear_probe_accuracy"])
    (output_dir / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    if make_plots:
        from sgd_experiments.plotting import plot_d_results
        plot_d_results(output_dir, summary, per_image, example_photos(image_ids, counts, data["labels"]))
    return summary


# Pick 6 of the photos used in the experiment to show in the report: 3 everyone agreed on
# (1 all-cat, 2 no-cat from different classes) and the 3 split photos closest to 30%, 50% and 70% cat.
def example_photos(image_ids: np.ndarray, counts: torch.Tensor, labels: torch.Tensor) -> list[dict]:
    from torchvision.datasets import CIFAR10

    test_set = CIFAR10(DATA_DIR, train=False, download=False)
    p = (counts[image_ids, CAT].double() / counts[image_ids].sum(1)).numpy()
    split = np.flatnonzero((p > 0) & (p < 1))
    no_cat = np.flatnonzero(p == 0)
    second = next(i for i in no_cat if labels[image_ids[i]] != labels[image_ids[no_cat[0]]])  # a different class
    chosen = [*np.flatnonzero(p == 1)[:1], no_cat[0], second]
    for target in (0.3, 0.5, 0.7):
        chosen.append(min((i for i in split if i not in chosen), key=lambda i: abs(p[i] - target)))
    examples = []
    for i in chosen:
        index = int(image_ids[i])
        examples.append({
            "image": test_set.data[index], "p": p[i], "unanimous": p[i] in (0.0, 1.0),
            "cat_votes": int(counts[index, CAT]), "votes": int(counts[index].sum()),
            "label": test_set.classes[int(labels[index])],
        })
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        help="A new directory. Defaults to results/d_N<n_images>_<date>_<time>, e.g. results/d_N500_2026-12-14_16-26-28.")
    parser.add_argument("--n-images", type=int, help="Override n_images (N).")
    parser.add_argument("--hidden-width", type=int, help="Override hidden_width (must be >= N).")
    parser.add_argument("--no-plots", action="store_true", help="Skip the PDF figures.")
    args = parser.parse_args()
    config = dict(DEFAULT_CONFIG)
    if args.n_images is not None:
        config["n_images"] = args.n_images
    if args.hidden_width is not None:
        config["hidden_width"] = args.hidden_width
    output_dir = args.output_dir or Path("results") / f"d_N{config['n_images']}_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    try:
        summary = run(config, output_dir, make_plots=not args.no_plots)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for row in summary.itertuples():
        print(f"{row.condition:16s} m={row.minibatch_size:2d} | measured={row.measured_noise_mean:.6g} "
              f"± {row.measured_noise_std:.2g} | predicted={row.predicted_noise_mean:.6g} | "
              + (f"mean z={row.z_score_mean:.2f}" if row.condition == "individual_votes" else "(rounding level)"))
    print(f"D results saved in {Path(output_dir).resolve()}")


if __name__ == "__main__":
    main()
