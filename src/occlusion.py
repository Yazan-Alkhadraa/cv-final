
"""T5: Approximate hand occlusion detection using OpenCV skin-color segmentation."""

import cv2
import numpy as np

from .contracts import CELL


_last = (None, None)  # one mask per frame, shared by tracking, occlusion and drawing


def skin_mask_of(image):
    """Skin mask at frame size, computed at half resolution. White-balanced on the paper
    so warm light is not read as skin."""
    global _last
    if _last[0] is image:
        return _last[1]
    h, w = image.shape[:2]
    half = cv2.resize(image, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_NEAREST)
    small = half[::4, ::4].reshape(-1, 3).astype(np.float32)
    lum = small.mean(axis=1)
    paper = np.median(small[lum >= np.percentile(lum, 70)], axis=0)
    gain = np.clip(paper.mean() / np.maximum(paper, 1), 0.7, 1.4)
    mask = _raw_skin(cv2.multiply(half, (*gain.tolist(), 0)))
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    _last = (image, mask)
    return mask


def detect_occluded_cells(
    image,
    H,
    rows,
    cols,
    cell_threshold=0.12,
):
    """
    Detect approximately skin-colored regions and map them to grid cells.

    Returns:
        bool array of shape (rows, cols).
        True means the cell is potentially occluded.
    """
    if image is None or H is None or rows <= 0 or cols <= 0:
        raise ValueError("Invalid image, homography, or grid dimensions")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a BGR color image")

    skin_mask = skin_mask_of(image)
    # H maps image coordinates to warped-grid coordinates.
    warped_mask = cv2.warpPerspective(
        skin_mask,
        H,
        (cols * CELL, rows * CELL),
        flags=cv2.INTER_NEAREST,
    )

    occluded = np.zeros((rows, cols), dtype=bool)

    for row in range(rows):
        for col in range(cols):
            y1 = row * CELL
            y2 = (row + 1) * CELL
            x1 = col * CELL
            x2 = (col + 1) * CELL

            cell_mask = warped_mask[y1:y2, x1:x2]
            coverage = np.count_nonzero(cell_mask) / cell_mask.size

            if coverage >= cell_threshold:
                occluded[row, col] = True

    return occluded


def _raw_skin(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

    # Broad skin-color ranges; these are approximate, not a hand classifier.
    hsv_mask = cv2.inRange(
        hsv,
        np.array([0, 20, 40], dtype=np.uint8),
        np.array([25, 180, 255], dtype=np.uint8),
    )

    hsv_mask2 = cv2.inRange(
        hsv,
        np.array([170, 20, 40], dtype=np.uint8),
        np.array([180, 180, 255], dtype=np.uint8),
    )

    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]

    ycrcb_mask = cv2.inRange(
        ycrcb,
        np.array([30, 130, 70], dtype=np.uint8),
        np.array([255, 185, 135], dtype=np.uint8),
    )

    skin_mask = cv2.bitwise_or(hsv_mask, hsv_mask2)
    skin_mask = cv2.bitwise_and(skin_mask, ycrcb_mask)

    # Remove small isolated regions and fill small gaps.
    kernel = np.ones((5, 5), dtype=np.uint8)
    skin_mask = cv2.morphologyEx(
        skin_mask, cv2.MORPH_OPEN, kernel
    )
    skin_mask = cv2.morphologyEx(
        skin_mask, cv2.MORPH_CLOSE, kernel
    )

    return skin_mask
