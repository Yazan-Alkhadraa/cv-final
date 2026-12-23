
"""T5: Approximate hand occlusion detection using OpenCV skin-color segmentation."""

import cv2
import numpy as np

from .contracts import CELL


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
