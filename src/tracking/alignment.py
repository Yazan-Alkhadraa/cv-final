"""Keeps one fixed sheet orientation across frames, and follows the sheet when detection fails."""

from dataclasses import replace

import cv2
import numpy as np

from ..contracts import CELL
from ..occlusion import skin_mask_of


def cell_similarity(a, b, rows, cols):
    """Normalized cross-correlation per cell between two warped grids, shape (rows, cols)."""
    def cells(img):
        small = cv2.resize(img, (cols * 24, rows * 24), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32)
        c = small.reshape(rows, 24, cols, 24).swapaxes(1, 2)[:, :, 3:21, 3:21]
        c = c - c.mean(axis=(2, 3), keepdims=True)
        return c / (np.sqrt((c * c).sum(axis=(2, 3), keepdims=True)) + 1e-6)

    return (cells(a) * cells(b)).sum(axis=(2, 3))


def reorient(det, reference, rows, cols):
    """Rotate `det` by k*90 degrees to match the reference. None if it is not the same sheet."""
    best = None
    for k in range(4):
        warped = np.rot90(det.warped, k)
        if warped.shape != reference.shape:
            continue
        score = float(np.median(cell_similarity(warped, reference, rows, cols)))
        if best is None or score > best[0]:
            best = (score, k, warped)
    if best is None or best[0] < 0.4:
        return None
    _, k, warped = best
    h, w = det.warped.shape
    turn = np.float64([
        np.eye(3),
        [[0, 1, 0], [-1, 0, w], [0, 0, 1]],
        [[-1, 0, w], [0, -1, h], [0, 0, 1]],
        [[0, -1, h], [1, 0, 0], [0, 0, 1]],
    ][k])
    H = turn @ det.H
    return replace(det, rows=rows, cols=cols, H=H, H_inv=np.linalg.inv(H),
                   warped=np.ascontiguousarray(warped), corners=np.roll(det.corners, -k, axis=0))


def follow(prev_gray, image, gray, H, rows, cols):
    """Optical-flow fallback (hand over the frame). Returns the new image->grid H, or None."""
    w, h = cols * CELL, rows * CELL
    quad = cv2.perspectiveTransform(
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), np.linalg.inv(H))
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, np.int32(quad), 255)
    mask[cv2.dilate(skin_mask_of(image), np.ones((15, 15), np.uint8)) > 0] = 0
    p0 = cv2.goodFeaturesToTrack(prev_gray, 200, 0.01, 7, mask=mask)
    if p0 is None or len(p0) < 12:
        return None
    lk = dict(winSize=(21, 21), maxLevel=3)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **lk)
    if p1 is None or st is None:
        return None
    back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **lk)
    if back is None or st2 is None:
        return None
    good = (
        (st.ravel() == 1)
        & (st2.ravel() == 1)
        & (np.linalg.norm(back - p0, axis=2).ravel() < 1.0)
    )
    if good.sum() < 12:
        return None
    M, inliers = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 2.0)
    if M is None or inliers is None or int(inliers.sum()) < 12:
        return None
    return H @ np.linalg.inv(M)
