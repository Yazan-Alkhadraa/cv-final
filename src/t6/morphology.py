"""Erosion, dilation, opening, closing, connected components (NumPy only)."""

import numpy as np


def _morph(image, kernel, op, fill):
    kh, kw = kernel.shape
    ay, ax = kh // 2, kw // 2
    h, w = image.shape
    padded = np.pad(image, ((ay, kh - 1 - ay), (ax, kw - 1 - ax)), constant_values=fill)
    out = np.full_like(image, fill)
    for dy, dx in zip(*np.nonzero(kernel)):  # loop over the kernel, not the pixels
        out = op(out, padded[dy : dy + h, dx : dx + w])
    return out


def erode(image, kernel):
    return _morph(image, kernel, np.minimum, 255)


def dilate(image, kernel):
    return _morph(image, kernel, np.maximum, 0)


def opening(image, kernel):
    return dilate(erode(image, kernel), kernel)


def closing(image, kernel):
    return erode(dilate(image, kernel), kernel)


def connected_components(binary, connectivity=8):
    """Run-based labeling with union-find.

    Returns (num_labels, labels, stats, centroids); label 0 is the background
    (its stats row is left as zeros). stats = x, y, width, height, area.
    """
    h, w = binary.shape
    edges = np.diff(np.pad(binary > 0, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    rows, starts = np.nonzero(edges == 1)
    ends = np.nonzero(edges == -1)[1]  # exclusive
    n = len(rows)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    reach = 1 if connectivity == 8 else 0
    first = np.searchsorted(rows, np.arange(h + 1))
    s, e = starts.tolist(), ends.tolist()
    for r in range(1, h):
        i, i_end = first[r - 1], first[r]
        j, j_end = first[r], first[r + 1]
        while i < i_end and j < j_end:
            if s[i] < e[j] + reach and s[j] < e[i] + reach:
                a, b = find(i), find(j)
                parent[max(a, b)] = min(a, b)
            if e[i] < e[j]:
                i += 1
            else:
                j += 1

    roots = np.array([find(i) for i in range(n)], int)
    unique, ids = np.unique(roots, return_inverse=True)
    count = len(unique) + 1
    ids = ids + 1

    labels = np.zeros((h, w), np.int32)
    lengths = ends - starts
    labels[binary > 0] = np.repeat(ids, lengths)

    x0, y0 = np.full(count, w), np.full(count, h)
    x1, y1 = np.zeros(count, int), np.zeros(count, int)
    np.minimum.at(x0, ids, starts)
    np.minimum.at(y0, ids, rows)
    np.maximum.at(x1, ids, ends)
    np.maximum.at(y1, ids, rows + 1)
    area = np.bincount(ids, lengths, count)

    stats = np.stack([x0, y0, x1 - x0, y1 - y0, area], axis=1).astype(np.int32)
    stats[0] = 0
    safe = np.maximum(area, 1)
    cx = np.bincount(ids, (starts + ends - 1) * lengths / 2, count) / safe
    cy = np.bincount(ids, rows * lengths, count) / safe
    return count, labels, stats, np.stack([cx, cy], axis=1)
