import numpy as np


def solve(A, b):
    U, values, Vt = np.linalg.svd(A, full_matrices=False)
    keep = values > values[0] * max(A.shape) * np.finfo(np.float64).eps
    projection = U[:, keep].T @ b
    denom = values[keep] if b.ndim == 1 else values[keep, None]
    theta = Vt[keep].T @ (projection / denom)
    return theta, int(keep.sum()), values
