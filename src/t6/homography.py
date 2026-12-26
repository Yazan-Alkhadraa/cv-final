"""Normalized DLT + RANSAC (NumPy only)."""

from itertools import combinations

import numpy as np


def _normalize(pts):
    """Centroid to origin, mean distance sqrt(2)."""
    mean = pts.mean(axis=0)
    dist = np.linalg.norm(pts - mean, axis=1).mean()
    s = np.sqrt(2) / max(dist, 1e-12)
    T = np.array([[s, 0, -s * mean[0]], [0, s, -s * mean[1]], [0, 0, 1]])
    return (pts - mean) * s, T


def project(H, pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    w = np.where(np.abs(p[:, 2:]) < 1e-12, 1e-12, p[:, 2:])
    return p[:, :2] / w


def dlt(src, dst):
    """H such that dst ~ H @ src, from N >= 4 point pairs."""
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need at least 4 matching points")
    s, Ts = _normalize(src)
    d, Td = _normalize(dst)
    x, y, u, v = s[:, 0], s[:, 1], d[:, 0], d[:, 1]
    o, z = np.ones_like(x), np.zeros_like(x)
    A = np.vstack(
        [
            np.stack([-x, -y, -o, z, z, z, u * x, u * y, u], axis=1),
            np.stack([z, z, z, -x, -y, -o, v * x, v * y, v], axis=1),
        ]
    )
    Hn = np.linalg.svd(A)[2][-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def _degenerate(p):
    """True if any 3 of the 4 points are (almost) collinear."""
    for a, b, c in combinations(p, 3):
        u, v = b - a, c - a
        if abs(u[0] * v[1] - u[1] * v[0]) <= 1e-3 * np.linalg.norm(u) * np.linalg.norm(
            v
        ):
            return True
    return False


def ransac_homography(
    src, dst, threshold=3.0, confidence=0.995, max_iters=2000, seed=0
):
    """Returns (H, inlier_mask), or (None, mask) on failure."""
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    n = len(src)
    best = np.zeros(n, bool)
    if n < 4:
        return None, best
    rng = np.random.default_rng(seed)
    needed, i = max_iters, 0
    while i < needed:
        i += 1
        idx = rng.choice(n, 4, replace=False)
        if _degenerate(src[idx]) or _degenerate(dst[idx]):
            continue
        H = dlt(src[idx], dst[idx])
        mask = np.linalg.norm(project(H, src) - dst, axis=1) < threshold
        if mask.sum() > best.sum():
            best = mask
            ratio = mask.mean() ** 4
            if ratio >= 1 - 1e-12:
                break
            needed = min(
                max_iters, int(np.ceil(np.log(1 - confidence) / np.log(1 - ratio)))
            )
    if best.sum() < 4:
        return None, best
    H = dlt(src[best], dst[best])
    refined = np.linalg.norm(project(H, src) - dst, axis=1) < threshold
    if refined.sum() >= best.sum():
        best, H = refined, dlt(src[refined], dst[refined])
    return H, best
