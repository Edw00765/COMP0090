import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

BATCHES = (1, 4, 16, 64)


def write_rows(path, rows):
    if not rows:
        raise ValueError(f"No rows to save in {path}")
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["regime"], r["batch_size"]].append(r)
    out = []
    for (regime, m), group in sorted(groups.items()):
        fields = dict(regime=regime, batch_size=m, n_seeds=len(group))
        for key in ("V_mean", "V_vote", "gap_measured", "gap_predicted",
                    "V_mean_theory", "V_vote_theory", "gap_mc_se", "loss_mean",
                    "loss_vote", "full_gradient_norm", "max_residual"):
            a = np.array([r[key] for r in group])
            fields[key + "_avg"] = float(a.mean())
            fields[key + "_sd"] = float(a.std(ddof=1)) if len(a) >= 2 else float("nan")
        out.append(fields)
    return out


def _norms(coef, K, dot_full, full_sq):
    m = coef.shape[1]
    if coef.shape[-1] == 1:
        a = coef[:, :, 0]
        second = np.einsum("bi,bij,bj->b", a, K, a) / m**2
    else:
        cc = coef @ coef.transpose(0, 2, 1)
        second = np.einsum("bij,bij->b", K, cc) / m**2
    cross = np.einsum("bij,bij->b", coef, dot_full) / m
    sq = second - 2. * cross + full_sq
    if not np.isfinite(sq).all() or np.min(sq) < -1e-10:
        raise ArithmeticError("Invalid squared gradient distance.")
    return np.maximum(sq, 0.)


def measure(state, draws=2000, image_draws=2048):
    Z, C, ids = (state[k] for k in ("Z", "counts", "ids"))
    pred, target = state["prediction"], state["targets"]
    seed, regime = int(state["seed"]), state["regime"]
    scale, alpha = state["vote_scale"], state["smoothing"]
    v = C.sum(1).astype(np.int64)
    w = v / v.sum()
    q = C / v[:, None]
    p = q[:, 3]
    binary = pred.shape[1] == 1
    raw_var = p * (1. - p) if binary else 1. - (q*q).sum(1)
    a = pred - target
    gram = Z @ Z.T
    j2 = np.diag(gram)
    full = Z.T @ (w[:, None] * a)
    centre = Z @ full
    full_sq = float((full**2).sum())
    base = float(w @ (j2 * (a**2).sum(1)) - full_sq)
    gap_i = j2 * scale**2 * raw_var
    extra = float(w @ gap_i)
    if base < -1e-10 or not np.isfinite(base + extra):
        raise ArithmeticError("Invalid covariance prediction.")
    base = max(0., base)
    if not np.isclose(state["loss_vote"] - state["loss_mean"], state["loss_gap_theory"],
                      atol=1e-10, rtol=1e-9):
        raise ArithmeticError("Loss-gap identity failed.")
    record_class = np.repeat(np.arange(C.size), C.ravel().astype(np.int64))
    rec_img, rec_label = divmod(record_class, 10)
    eye = np.eye(10)
    rows = []
    for m in BATCHES:
        rng = np.random.default_rng([601, seed, m])
        sq_vote, sq_mean = [], []
        for start in range(0, draws, 128):
            r = rng.integers(len(rec_img), size=(min(128, draws - start), m))
            i, y = rec_img[r], rec_label[r]
            c_vote = (pred[i] - (y == 3)[..., None].astype(float) if binary
                      else pred[i] - (scale * eye[y] + alpha / 10.))
            K = gram[i[:, :, None], i[:, None, :]]
            dot = centre[i]
            sq_vote.append(_norms(c_vote, K, dot, full_sq))
            sq_mean.append(_norms(a[i], K, dot, full_sq))
        vm, vv = np.concatenate(sq_mean), np.concatenate(sq_vote)
        delta = vv - vm
        se = float(delta.std(ddof=1) / np.sqrt(draws))
        error = float(delta.mean() - extra / m)
        rows.append(dict(regime=regime, seed=seed, batch_size=m, n_images=len(v),
                         n_records=int(v.sum()), draws=draws, rank=state["rank"],
                         n_parameters=state["theta"].size, smoothing=alpha,
                         max_residual=state["max_residual"], full_gradient_norm=full_sq**.5,
                         loss_mean=state["loss_mean"], loss_vote=state["loss_vote"],
                         loss_gap_theory=state["loss_gap_theory"],
                         V_mean=float(vm.mean()), V_vote=float(vv.mean()),
                         gap_measured=float(delta.mean()), gap_predicted=extra / m,
                         V_mean_theory=base / m, V_vote_theory=(base + extra) / m,
                         gap_mc_se=se, gap_z=error / se if se else float("nan")))
    rng = np.random.default_rng([602, seed])
    samples = rng.multinomial(image_draws, q)
    if binary:
        diffs = (p[:, None] - (np.arange(10) == 3))**2
    else:
        diffs = scale**2 * (1. + (q*q).sum(1, keepdims=True) - 2. * q)
    local = j2 * (samples * diffs).sum(1) / image_draws
    photos = []
    for i, idx in enumerate(ids):
        record = dict(regime=regime, seed=seed, image_id=int(idx), votes=int(v[i]),
                      p_cat=float(p[i]), vote_weight=float(w[i]), jacobian_squared=float(j2[i]),
                      target_variance=float(scale**2 * raw_var[i]), conditional_draws=image_draws,
                      local_measured=float(local[i]), local_predicted=float(gap_i[i]))
        for m in BATCHES:
            record[f"contribution_m{m}"] = float(w[i] * local[i] / m)
            record[f"theory_m{m}"] = float(w[i] * gap_i[i] / m)
        photos.append(record)
    return rows, photos


def save(folder, rows, photos, *, plots=True, synthetic=False):
    summary = aggregate(rows)
    write_rows(folder / "per_seed.csv", rows)
    write_rows(folder / "summary.csv", summary)
    write_rows(folder / "per_image.csv", photos)
    if plots:
        from .plotting import plot_vote_results

        plot_vote_results(folder, summary, photos, synthetic=synthetic)
    return summary
