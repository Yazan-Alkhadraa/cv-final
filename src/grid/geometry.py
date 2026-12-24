"""T2 (Student B). Corner ordering, homographies, cell map."""

import cv2
import numpy as np
from ..contracts import CELL, DIRECTIONS


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Clockwise on screen (y points down), starting at the corner with the smallest x + y."""
    pts = np.float32(pts).reshape(4, 2)
    centre = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def align_corners(pts: np.ndarray, previous: np.ndarray) -> np.ndarray:
    """Cyclic shift that best matches the previous corners, so identity survives rotation."""
    pts = order_corners(pts)
    shifts = [np.roll(pts, k, axis=0) for k in range(4)]
    return min(shifts, key=lambda s: float(np.linalg.norm(s - previous, axis=1).sum()))


def homography(corners: np.ndarray, width: int, height: int):
    dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    H = cv2.getPerspectiveTransform(np.float32(corners), dst)
    return H, np.linalg.inv(H)


def side_lengths(corners: np.ndarray):
    """(width, height) as the mean of opposite sides."""
    d = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    return (d[0] + d[2]) / 2, (d[1] + d[3]) / 2


PAD = CELL // 4


def _letter_ink(warped: np.ndarray) -> np.ndarray:
    """Binary image of the letters, with the cell borders removed."""
    ink = cv2.adaptiveThreshold(
        warped, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 8
    )
    n = int(CELL * 0.7)  # longer than any letter stroke
    horiz = cv2.morphologyEx(
        cv2.dilate(ink, np.ones((3, 1), np.uint8)),
        cv2.MORPH_OPEN,
        np.ones((1, n), np.uint8),
    )
    vert = cv2.morphologyEx(
        cv2.dilate(ink, np.ones((1, 3), np.uint8)),
        cv2.MORPH_OPEN,
        np.ones((n, 1), np.uint8),
    )
    lines = cv2.dilate(horiz | vert, np.ones((3, 3), np.uint8))
    return ink & ~lines


def _letter_centre(crop: np.ndarray):
    """(x, y) of the letter's box centre inside a padded binary crop, or None."""
    stats = cv2.connectedComponentsWithStats(crop, connectivity=8)[2][1:]
    x, y, bw, bh, area = stats.T
    mid = crop.shape[0] / 2
    dist = np.hypot(x + bw / 2 - mid, y + bh / 2 - mid)
    keep = (
        (area >= 0.01 * CELL**2)
        & (bh >= 0.25 * CELL)
        & (bh < 0.8 * CELL)
        & (bw >= 0.1 * CELL)
        & (bw < 0.8 * CELL)
        & (dist < 0.4 * CELL)
    )
    if not keep.any():
        return None
    i = np.where(keep)[0][np.argmin(dist[keep])]
    return float(x[i] + bw[i] / 2), float(y[i] + bh[i] / 2)


def cell_map(detection):
    """{(row, col): {"centre": (x, y) in the image, "neighbours": [(row, col), ...]}}"""
    rows, cols = detection.rows, detection.cols
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    centres = []
    padded = cv2.copyMakeBorder(
        _letter_ink(detection.warped), PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0
    )
    size = CELL + 2 * PAD
    offsets = np.full((rows, cols, 2), np.nan)
    for r, c in cells:
        x0, y0 = c * CELL, r * CELL
        found = _letter_centre(padded[y0 : y0 + size, x0 : x0 + size])
        if found:
            offsets[r, c] = found[0] - PAD, found[1] - PAD

    # a row or column with no detections falls back to the cell middle
    offsets[:, np.isnan(offsets[..., 0]).all(axis=0), 0] = CELL / 2
    offsets[np.isnan(offsets[..., 1]).all(axis=1), :, 1] = CELL / 2
    dx = np.nanmedian(offsets[..., 0], axis=0)  # one per column
    dy = np.nanmedian(offsets[..., 1], axis=1)  # one per row
    centres = [(c * CELL + dx[c], r * CELL + dy[r]) for r, c in cells]
    centres = np.float32(centres).reshape(-1, 1, 2)
    centres = cv2.perspectiveTransform(centres, detection.H_inv).reshape(-1, 2)
    return {
        (r, c): {
            "centre": (float(x), float(y)),
            "neighbours": [
                (r + dr, c + dc)
                for dr, dc in DIRECTIONS
                if 0 <= r + dr < rows and 0 <= c + dc < cols
            ],
        }
        for (r, c), (x, y) in zip(cells, centres)
    }
