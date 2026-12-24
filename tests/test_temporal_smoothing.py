
import cv2
import numpy as np

from src.render.renderer import AROverlayRenderer


def test_temporal_smoothing_reduces_jitter():
    renderer = AROverlayRenderer(smoothing=0.25)

    rows = 10
    cols = 10

    width = cols * 64
    height = rows * 64

    grid_corners = np.float32([
        [0, 0],
        [width, 0],
        [width, height],
        [0, height],
    ])

    base_corners = np.float32([
        [70, 110],
        [670, 110],
        [670, 710],
        [70, 710],
    ])

    raw_positions = []
    smoothed_positions = []

    # Simulate 20 frames with small position fluctuations.
    offsets = [
        0, 5, -4, 6, -5,
        4, -6, 5, -3, 6,
        -5, 4, -4, 5, -6,
        3, -5, 6, -4, 0
    ]

    for offset in offsets:
        current_corners = base_corners + np.float32([
            [offset, 0],
            [offset, 0],
            [offset, 0],
            [offset, 0],
        ])

        H_inv = cv2.getPerspectiveTransform(
            grid_corners,
            current_corners,
        )

        H_smoothed = renderer._smooth_homography(
            H_inv,
            rows,
            cols,
        )

        smoothed_corners = cv2.perspectiveTransform(
            grid_corners.reshape(-1, 1, 2),
            H_smoothed,
        ).reshape(4, 2)

        raw_positions.append(current_corners)
        smoothed_positions.append(smoothed_corners)

    raw_positions = np.array(raw_positions)
    smoothed_positions = np.array(smoothed_positions)

    raw_jitter = np.mean(
        np.linalg.norm(
            np.diff(raw_positions, axis=0),
            axis=2,
        )
    )

    smoothed_jitter = np.mean(
        np.linalg.norm(
            np.diff(smoothed_positions, axis=0),
            axis=2,
        )
    )

    print(f"\nRaw jitter: {raw_jitter:.3f} px")
    print(f"Smoothed jitter: {smoothed_jitter:.3f} px")

    assert smoothed_jitter < raw_jitter, (
        "Temporal smoothing did not reduce jitter"
    )
