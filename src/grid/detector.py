"""T2 (Student B). Contours -> convex quads -> the one with a regular letter grid inside."""

import cv2
import numpy as np
from ..contracts import CELL, GridDetection
from .geometry import align_corners, homography, order_corners, side_lengths
from .structure import analyse, clean_ink

PROBE = 640  # longest side of the probe warp used to analyse a candidate


class _Closed:
    """Gentler adaptive threshold + closing, for thin or pale frames."""

    def __init__(self, base, close):
        self.gray, self.close = base.gray, close

    def binary(self, gray):
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        b = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3
        )
        return cv2.morphologyEx(
            b, cv2.MORPH_CLOSE, np.ones((self.close, self.close), np.uint8)
        )


def _fit_axis(coords, n, length):
    """Fit evenly spaced cells to letter centres; return grid start and end."""
    idx = np.clip((coords * n / length).astype(int), 0, n - 1)
    used = np.unique(idx)
    medians = [np.median(coords[idx == i]) for i in used]
    pitch, start = np.polyfit(used + 0.5, medians, 1)
    return start, start + n * pitch


class ContourGridDetector:
    def __init__(self, preprocessor, max_side=960, min_area=0.02, max_candidates=12):
        self.pre = preprocessor
        self.max_side, self.min_area, self.max_candidates = (
            max_side,
            min_area,
            max_candidates,
        )

    def _tighten(self, gray, corners, rows, cols):
        w, h = cols * CELL, rows * CELL
        H, H_inv = homography(corners, w, h)
        ink = clean_ink(self.pre.binary(cv2.warpPerspective(gray, H, (w, h))))
        centres = cv2.connectedComponentsWithStats(ink)[3][1:]
        x0, x1 = _fit_axis(centres[:, 0], cols, w)
        y0, y1 = _fit_axis(centres[:, 1], rows, h)
        box = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(box, H_inv).reshape(4, 2)

    def candidates(self, gray):
        """Convex quadrilaterals in full-resolution coordinates, found on a downscaled copy."""
        scale = min(1.0, self.max_side / max(gray.shape))
        small = (
            cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if scale < 1
            else gray
        )
        contours, _ = cv2.findContours(
            self.pre.binary(small), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        quads = []
        for contour in contours:
            if cv2.contourArea(contour) < self.min_area * small.size:
                continue
            approx = cv2.approxPolyDP(
                contour, 0.02 * cv2.arcLength(contour, True), True
            )
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quads.append(
                    (
                        cv2.contourArea(approx),
                        approx.reshape(4, 2).astype(np.float32) / scale,
                    )
                )
        quads.sort(key=lambda q: q[0])  # smallest first: inner edge of a thick frame
        unique = []
        for area, quad in quads:
            duplicate = any(
                area / a < 1.2
                and np.linalg.norm(quad.mean(0) - q.mean(0)) < 0.03 * np.sqrt(a)
                for a, q in unique
            )
            if not duplicate:
                unique.append((area, quad))
        return [q for _, q in unique[::-1][: self.max_candidates]]

    def _detect(self, bgr, hint_corners=None):
        gray = self.pre.gray(bgr)
        best = None
        for quad in self.candidates(gray):
            corners = (
                order_corners(quad)
                if hint_corners is None
                else align_corners(quad, hint_corners)
            )
            width, height = side_lengths(corners)
            k = PROBE / max(width, height)
            w, h = max(64, int(width * k)), max(64, int(height * k))
            H, _ = homography(corners, w, h)
            probe = cv2.warpPerspective(gray, H, (w, h))
            result = analyse(self.pre.binary(probe))
            if result and (best is None or result[2] > best[3]):
                best = (corners, *result)
        if best is None:
            return None  # "no grid"
        corners, rows, cols, score = best
        corners = self._refine(gray, corners)
        corners = self._tighten(gray, corners, rows, cols)
        H, H_inv = homography(corners, cols * CELL, rows * CELL)
        warped = cv2.warpPerspective(gray, H, (cols * CELL, rows * CELL))
        return GridDetection(corners, rows, cols, H, H_inv, warped, score)

    def detect(self, bgr, hint_corners=None):
        default = self.pre
        try:
            for pre in (default, _Closed(default, 3), _Closed(default, 5)):
                self.pre = pre
                found = self._detect(bgr, hint_corners)
                if found is not None:
                    return found
            return None
        finally:
            self.pre = default

    @staticmethod
    def _refine(gray, corners, window=5, max_shift=4.0):
        """Sub-pixel refinement; a corner that jumps too far keeps its original position."""
        refined = corners.reshape(-1, 1, 2).copy()
        cv2.cornerSubPix(
            gray,
            refined,
            (window, window),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01),
        )
        refined = refined.reshape(4, 2)
        moved = np.linalg.norm(refined - corners, axis=1) > max_shift
        refined[moved] = corners[moved]
        return refined
