"""Inverse warping with bilinear interpolation (vectorized, no pixel loops)."""

import numpy as np


def warp_perspective(image, H, size, border_value=0):
    width, height = size
    xs, ys = np.meshgrid(np.arange(width), np.arange(height))
    pts = np.stack([xs, ys, np.ones_like(xs)]).reshape(3, -1).astype(np.float64)

    # inverse mapping: every destination pixel asks where it came from
    sx, sy, sw = np.linalg.inv(H) @ pts
    sw = np.where(np.abs(sw) < 1e-12, 1e-12, sw)
    h, w = image.shape[:2]
    sx = np.clip(sx / sw, -2, w + 1)
    sy = np.clip(sy / sw, -2, h + 1)

    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    fx, fy = sx - x0, sy - y0
    img = image.astype(np.float64)
    if img.ndim == 2:
        img = img[..., None]

    def sample(x, y):
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        values = img[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
        return np.where(inside[:, None], values, border_value)

    fx, fy = fx[:, None], fy[:, None]
    top = sample(x0, y0) * (1 - fx) + sample(x0 + 1, y0) * fx
    bottom = sample(x0, y0 + 1) * (1 - fx) + sample(x0 + 1, y0 + 1) * fx
    out = top * (1 - fy) + bottom * fy
    out = np.clip(np.rint(out), 0, 255).astype(image.dtype)
    return out.reshape((height, width) + image.shape[2:])
