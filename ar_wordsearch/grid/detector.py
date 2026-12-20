"""T2 (Student B). Contours -> convex quads -> the one with a regular letter grid inside."""
import cv2
import numpy as np
from time import perf_counter

from ..contracts import CELL, GridDetection
from .geometry import align_corners, homography, order_corners, side_lengths
from .structure import analyse

PROBE = 640


class ContourGridDetector:
    def __init__(
        self,
        preprocessor,
        max_side=960,
        min_area=0.02,
        max_candidates=12,
        profiling=False,
    ):
        self.pre = preprocessor
        self.max_side = max_side
        self.min_area = min_area
        self.max_candidates = max_candidates
        self.profiling = profiling
        self.last_profile = {}

    def candidates(self, gray):
        """Convex quadrilaterals in full-resolution coordinates, found on a downscaled copy."""
        scale = min(1.0, self.max_side / max(gray.shape))
        small = cv2.resize(
            gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        ) if scale < 1 else gray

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

        quads.sort(key=lambda q: q[0])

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

    def detect(self, bgr, hint_corners=None):
        total_start = perf_counter() if self.profiling else 0.0

        # 1. Grayscale
        t0 = perf_counter() if self.profiling else 0.0
        gray = self.pre.gray(bgr)
        grayscale_ms = (perf_counter() - t0) * 1000 if self.profiling else 0.0

        # 2. Candidate extraction
        t0 = perf_counter() if self.profiling else 0.0
        quads = self.candidates(gray)
        candidate_extraction_ms = (
            (perf_counter() - t0) * 1000 if self.profiling else 0.0
        )

        best = None
        accepted_count = 0

        warp_ms = 0.0
        preprocess_ms = 0.0
        analysis_ms = 0.0

        analysis_profile_totals = {
            "analysis_clean_ink_ms": 0.0,
            "analysis_profile_x_ms": 0.0,
            "analysis_profile_y_ms": 0.0,
            "analysis_fill_ratio_ms": 0.0,
            "analysis_analyse_total_ms": 0.0,
        }

        # 3. Candidate evaluation
        for quad in quads:
            corners = (
                order_corners(quad)
                if hint_corners is None
                else align_corners(quad, hint_corners)
            )

            width, height = side_lengths(corners)
            k = PROBE / max(width, height)
            w, h = max(64, int(width * k)), max(64, int(height * k))

            t0 = perf_counter() if self.profiling else 0.0
            H, _ = homography(corners, w, h)
            probe = cv2.warpPerspective(gray, H, (w, h))
            if self.profiling:
                warp_ms += (perf_counter() - t0) * 1000

            t0 = perf_counter() if self.profiling else 0.0
            binary = self.pre.binary(probe)
            if self.profiling:
                preprocess_ms += (perf_counter() - t0) * 1000

            t0 = perf_counter() if self.profiling else 0.0

            if self.profiling:
                result, analysis_profile = analyse(binary, profile=True)

                for name, value in analysis_profile.items():
                    key = f"analysis_{name}"
                    analysis_profile_totals[key] = (
                    analysis_profile_totals.get(key, 0.0) + value
                )
            else:
                result = analyse(binary)

            if self.profiling:
                analysis_ms += (perf_counter() - t0) * 1000

            if result:
                accepted_count += 1
                if best is None or result[2] > best[3]:
                    best = (corners, *result)

        # No valid grid
        if best is None:
            if self.profiling:
                self.last_profile = {
                    "grayscale_ms": grayscale_ms,
                    "candidate_extraction_ms": candidate_extraction_ms,
                    "candidate_warp_ms": warp_ms,
                    "candidate_preprocess_ms": preprocess_ms,
                    "candidate_analysis_ms": analysis_ms,
                    "candidate_evaluation_ms": warp_ms + preprocess_ms + analysis_ms,
                    "refinement_ms": 0.0,
                    "final_warp_ms": 0.0,
                    "total_ms": (perf_counter() - total_start) * 1000,
                    "candidate_count": len(quads),
                    "accepted_count": accepted_count,
                **analysis_profile_totals,
                }
            return None

        corners, rows, cols, score = best

        # 4. Corner refinement
        t0 = perf_counter() if self.profiling else 0.0
        corners = self._refine(gray, corners)
        refinement_ms = (
            (perf_counter() - t0) * 1000 if self.profiling else 0.0
        )

        # 5. Final warp
        t0 = perf_counter() if self.profiling else 0.0
        H, H_inv = homography(corners, cols * CELL, rows * CELL)
        warped = cv2.warpPerspective(
            gray, H, (cols * CELL, rows * CELL)
        )
        final_warp_ms = (
            (perf_counter() - t0) * 1000 if self.profiling else 0.0
        )

        if self.profiling:
            self.last_profile = {
                "grayscale_ms": grayscale_ms,
                "candidate_extraction_ms": candidate_extraction_ms,
                "candidate_warp_ms": warp_ms,
                "candidate_preprocess_ms": preprocess_ms,
                "candidate_analysis_ms": analysis_ms,
                "candidate_evaluation_ms": warp_ms + preprocess_ms + analysis_ms,
                "refinement_ms": refinement_ms,
                "final_warp_ms": final_warp_ms,
                "total_ms": (perf_counter() - total_start) * 1000,
                "candidate_count": len(quads),
                "accepted_count": accepted_count,
                **analysis_profile_totals,
            }

        return GridDetection(corners, rows, cols, H, H_inv, warped, score)
    @staticmethod
    def _refine(gray, corners, window=5, max_shift=4.0):
        """Sub-pixel refinement; a corner that jumps too far keeps its original position."""
        refined = corners.reshape(-1, 1, 2).copy()

        cv2.cornerSubPix(
            gray,
            refined,
            (window, window),
            (-1, -1),
            (
                cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                30,
                0.01,
            ),
        )

        refined = refined.reshape(4, 2)
        moved = np.linalg.norm(refined - corners, axis=1) > max_shift
        refined[moved] = corners[moved]

        return refined