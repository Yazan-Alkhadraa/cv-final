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


def cell_map(detection):
    """{(row, col): {"centre": (x, y) in the image, "neighbours": [(row, col), ...]}}"""
    rows, cols = detection.rows, detection.cols
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    centres = np.float32([[(c + 0.5) * CELL, (r + 0.5) * CELL] for r, c in cells]).reshape(-1, 1, 2)
    centres = cv2.perspectiveTransform(centres, detection.H_inv).reshape(-1, 2)
    return {
        (r, c): {
            "centre": (float(x), float(y)),
            "neighbours": [(r + dr, c + dc) for dr, dc in DIRECTIONS
                           if 0 <= r + dr < rows and 0 <= c + dc < cols],
        }
        for (r, c), (x, y) in zip(cells, centres)
    }
