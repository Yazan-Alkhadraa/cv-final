import cv2
import matplotlib.pyplot as plt
import numpy as np

from ..contracts import CELL
from .homography import dlt, project, ransac_homography
from .morphology import closing, connected_components
from .template_matching import match_template
from .warping import warp_perspective


def _boxes(binary, stats):
    out = np.zeros_like(binary)
    for x, y, w, h, _ in stats[1:]:
        cv2.rectangle(out, (int(x), int(y)), (int(x + w - 1), int(y + h - 1)), 255, 1)
    return out


def _rows(gray, binary, det):
    """Yields (title, opencv_result, our_result, diff_scale)."""
    k = np.ones((5, 5), np.uint8)
    yield "closing 5x5", cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k), closing(
        binary, k
    ), 1

    ref = cv2.connectedComponentsWithStats(binary, connectivity=8)[2]
    ours = connected_components(binary)[2]
    yield "components", _boxes(binary, ref), _boxes(binary, ours), 1

    if det is None:
        return
    size = (det.cols * CELL, det.rows * CELL)
    w, h = size
    yield (
        "warp",
        cv2.warpPerspective(gray, det.H, size),
        warp_perspective(gray, det.H, size),
        10,
    )

    box = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H_ref = cv2.getPerspectiveTransform(np.float32(det.corners), box)
    yield (
        "DLT",
        cv2.warpPerspective(gray, H_ref, size),
        cv2.warpPerspective(gray, dlt(det.corners, box), size),
        10,
    )

    # same synthetic points and outliers as check_homography
    rng = np.random.default_rng(1)
    src = rng.uniform([0, 0], [w, h], (100, 2))
    noisy = project(det.H_inv, src) + rng.normal(0, 0.5, (100, 2))
    noisy[:30] += rng.uniform(30, 100, (30, 2))
    H_ref = cv2.findHomography(src, noisy, cv2.RANSAC, 3.0)[0]
    H_ours = ransac_homography(src, noisy)[0]
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP  # H maps grid -> image
    yield (
        "RANSAC",
        cv2.warpPerspective(gray, H_ref, size, flags=flags),
        cv2.warpPerspective(gray, H_ours, size, flags=flags),
        10,
    )

    cell = det.warped[:CELL, :CELL]
    patch = cell[8:56, 8:56]
    yield (
        "NCC map",
        cv2.matchTemplate(cell, patch, cv2.TM_CCOEFF_NORMED),
        match_template(cell, patch),
        1e-3,
    )


def show(name, gray, binary, det):
    for title, ref, ours, _ in _rows(gray, binary, det):
        diff = np.abs(ref.astype(float) - ours.astype(float))
        fig, axes = plt.subplots(2, 1, figsize=(7, 8))
        for ax, image, label in zip(
            axes, (ref, ours), ("OpenCV", "Core implementation")
        ):
            ax.imshow(image, cmap="gray")
            ax.set_title(label)
            ax.axis("off")
        fig.suptitle(f"{name} | {title} | max diff = {diff.max():.2g}")
        fig.tight_layout()
        plt.show()  # close the window to continue
