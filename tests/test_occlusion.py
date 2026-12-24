
import cv2
import numpy as np

from src.occlusion import detect_occluded_cells
from src.contracts import CELL


def test_hand_occlusion_detects_skin_region():
    rows, cols = 3, 3

    # Synthetic BGR image with a skin-colored region.
    image = np.zeros((rows * CELL, cols * CELL, 3), dtype=np.uint8)
    image[:] = (180, 180, 180)

    # Approximate skin-colored patch in the center cell.
    image[ CELL:2 * CELL, CELL:2 * CELL] = (100, 150, 200)

    H = np.eye(3, dtype=np.float32)

    occluded = detect_occluded_cells(
        image,
        H,
        rows,
        cols,
    )

    assert occluded.shape == (rows, cols)
    assert occluded[1, 1], "Center cell should be detected as occluded"


def test_no_occlusion_returns_empty_mask():
    rows, cols = 3, 3

    image = np.full(
        (rows * CELL, cols * CELL, 3),
        (180, 180, 180),
        dtype=np.uint8,
    )

    H = np.eye(3, dtype=np.float32)

    occluded = detect_occluded_cells(
        image,
        H,
        rows,
        cols,
    )

    assert occluded.shape == (rows, cols)
    assert not np.any(occluded)
