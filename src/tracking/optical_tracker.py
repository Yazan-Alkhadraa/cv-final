"""Lucas-Kanade optical-flow tracker for a detected paper quadrilateral."""

from __future__ import annotations

import cv2
import numpy as np


class OpticalTracker:
    """Track paper corners between frames using forward/backward LK + RANSAC.

    Public API intentionally matches TrackingController:
      initialize(image, corners), update(image), gray(image),
      is_stable(), is_blurry(), reset().
    """

    def __init__(
        self,
        max_points: int = 240,
        min_points: int = 12,
        stable_frames: int = 3,
        stable_motion: float = 1.5,
        fb_threshold: float = 1.25,
        ransac_threshold: float = 2.5,
        blur_threshold: float = 24.0,
    ):
        self.max_points = int(max_points)
        self.min_points = int(min_points)
        self.stable_frames_required = int(stable_frames)
        self.stable_motion = float(stable_motion)
        self.fb_threshold = float(fb_threshold)
        self.ransac_threshold = float(ransac_threshold)
        self.blur_threshold = float(blur_threshold)
        self.reset()

    @staticmethod
    def gray(image: np.ndarray) -> np.ndarray:
        if image is None:
            raise ValueError("image is None")
        if image.ndim == 2:
            return image
        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        raise ValueError(f"unsupported image shape: {image.shape}")

    def reset(self) -> None:
        self.prev_gray: np.ndarray | None = None
        self.points: np.ndarray | None = None
        self.corners: np.ndarray | None = None
        self.error: float | None = None
        self.motion: float = float("inf")
        self.stable_count = 0
        self.blur_score = 0.0
        self.image_shape = None

    def _paper_mask(self, shape, corners: np.ndarray) -> np.ndarray:
        mask = np.zeros(shape[:2], dtype=np.uint8)
        polygon = np.round(corners).astype(np.int32)
        cv2.fillConvexPoly(mask, polygon, 255)
        # Keep points away from the outer paper edge, where background features
        # can otherwise dominate the homography.
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1)
        return mask

    def _detect_points(
        self, gray: np.ndarray, corners: np.ndarray
    ) -> np.ndarray | None:
        mask = self._paper_mask(gray.shape, corners)
        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_points,
            qualityLevel=0.008,
            minDistance=5,
            blockSize=7,
            useHarrisDetector=False,
            mask=mask,
        )
        if points is None or len(points) < self.min_points:
            return None
        return np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)

    @staticmethod
    def _valid_quad(corners: np.ndarray, image_shape) -> bool:
        if corners is None or corners.shape != (4, 2):
            return False
        if not np.isfinite(corners).all():
            return False
        contour = corners.astype(np.float32).reshape(-1, 1, 2)
        if not cv2.isContourConvex(contour):
            return False
        area = abs(float(cv2.contourArea(contour)))
        h, w = image_shape[:2]
        return area >= max(400.0, 0.002 * w * h)

    def initialize(self, image: np.ndarray, corners: np.ndarray) -> bool:
        gray = self.gray(image)
        quad = np.asarray(corners, dtype=np.float32).reshape(-1, 2).copy()
        if not self._valid_quad(quad, gray.shape):
            self.reset()
            return False
        points = self._detect_points(gray, quad)
        if points is None:
            self.reset()
            return False
        self.prev_gray = gray.copy()
        self.points = points
        self.corners = quad
        self.image_shape = gray.shape
        self.error = 0.0
        self.motion = 0.0
        self.stable_count = 0
        self._update_blur_score(gray)
        return True

    @staticmethod
    def _refine_corners(
        gray: np.ndarray,
        corners: np.ndarray,
        window: int = 5,
        max_shift: float = 4.0,
    ) -> np.ndarray:
        """Sub-pixel snap of tracked corners, guarding against bad jumps."""
        original = np.asarray(corners, dtype=np.float32).reshape(4, 2)
        refined = original.reshape(-1, 1, 2).copy()
        try:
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
        except cv2.error:
            return original
        refined = refined.reshape(4, 2)
        moved = np.linalg.norm(refined - original, axis=1)
        valid = np.isfinite(refined).all(axis=1) & (moved <= max_shift)
        result = original.copy()
        result[valid] = refined[valid].astype(np.float32)
        return result

    def _update_blur_score(self, gray: np.ndarray) -> None:
        if self.corners is None:
            self.blur_score = 0.0
            return
        mask = self._paper_mask(gray.shape, self.corners)
        lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
        values = lap[mask > 0]
        self.blur_score = float(values.var()) if values.size else 0.0

    def update(self, image: np.ndarray) -> bool:
        if self.prev_gray is None or self.points is None or self.corners is None:
            return False

        gray = self.gray(image)
        self.image_shape = gray.shape
        lk = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        next_points, status_fwd, err = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.points, None, **lk
        )
        if next_points is None or status_fwd is None:
            return False

        back_points, status_back, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.prev_gray, next_points, None, **lk
        )
        if back_points is None or status_back is None:
            return False

        old = self.points.reshape(-1, 2)
        new = next_points.reshape(-1, 2)
        back = back_points.reshape(-1, 2)
        fb_error = np.linalg.norm(back - old, axis=1)
        valid = (
            (status_fwd.reshape(-1) == 1)
            & (status_back.reshape(-1) == 1)
            & np.isfinite(new).all(axis=1)
            & (fb_error < self.fb_threshold)
        )
        if int(valid.sum()) < self.min_points:
            return False

        old_good = old[valid]
        new_good = new[valid]
        transform, inliers = cv2.findHomography(
            old_good,
            new_good,
            cv2.RANSAC,
            self.ransac_threshold,
        )
        if transform is None or inliers is None or not np.isfinite(transform).all():
            return False

        inlier_mask = inliers.reshape(-1).astype(bool)
        inlier_count = int(inlier_mask.sum())
        if inlier_count < self.min_points:
            return False
        inlier_ratio = inlier_count / max(1, len(inlier_mask))
        if inlier_ratio < 0.45:
            return False

        tracked_corners = cv2.perspectiveTransform(
            self.corners.reshape(-1, 1, 2), transform
        ).reshape(4, 2)
        if not self._valid_quad(tracked_corners, gray.shape):
            return False

        motion = np.linalg.norm(new_good[inlier_mask] - old_good[inlier_mask], axis=1)
        self.motion = float(np.median(motion))
        self.error = float(np.median(fb_error[valid]))
        if self.motion <= self.stable_motion:
            self.stable_count += 1
        else:
            self.stable_count = 0

        self.corners = tracked_corners.astype(np.float32)
        self.prev_gray = gray.copy()
        refreshed = self._detect_points(gray, self.corners)
        if refreshed is None:
            # Retain the tracked inliers if replenishing feature points fails.
            refreshed = new_good[inlier_mask].astype(np.float32).reshape(-1, 1, 2)
        if len(refreshed) < self.min_points:
            return False
        self.points = refreshed
        self._update_blur_score(gray)
        return True

    def reanchor(
        self,
        tracked_at_anchor: np.ndarray,
        detected_at_anchor: np.ndarray,
        *,
        alpha: float = 0.5,
        max_shift: float = 80.0,
        min_shift: float = 0.75,
    ) -> bool:
        """Remove accumulated drift using an absolute grid detection.

        ``tracked_at_anchor`` and ``detected_at_anchor`` are the tracked and
        detected quads in the same (older) anchor frame. The correction is
        expressed in grid coordinates and carried to the current frame with
        the tracked motion, so a detection that finished a few frames late is
        still usable without waiting or adding motion lag.
        """
        if self.corners is None or self.image_shape is None:
            return False
        anchor_tracked = np.asarray(tracked_at_anchor, dtype=np.float32).reshape(-1, 2)
        anchor_detected = np.asarray(detected_at_anchor, dtype=np.float32).reshape(
            -1, 2
        )
        if anchor_tracked.shape != (4, 2) or anchor_detected.shape != (4, 2):
            return False
        if not (
            np.isfinite(anchor_tracked).all() and np.isfinite(anchor_detected).all()
        ):
            return False

        unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        try:
            tracked_anchor_h = cv2.getPerspectiveTransform(unit, anchor_tracked)
            detected_anchor_h = cv2.getPerspectiveTransform(unit, anchor_detected)
            current_h = cv2.getPerspectiveTransform(
                unit, np.asarray(self.corners, dtype=np.float32).reshape(4, 2)
            )
            if (
                not np.isfinite(tracked_anchor_h).all()
                or not np.isfinite(detected_anchor_h).all()
                or not np.isfinite(current_h).all()
                or abs(float(np.linalg.det(tracked_anchor_h))) < 1e-12
            ):
                return False
            # Map the detection's grid-coordinate correction into the current
            # frame: current_H @ inv(tracked_anchor_H) @ detected_anchor_H.
            correction = current_h @ np.linalg.inv(tracked_anchor_h) @ detected_anchor_h
            corrected = cv2.perspectiveTransform(
                unit.reshape(-1, 1, 2), correction
            ).reshape(4, 2)
        except (cv2.error, np.linalg.LinAlgError):
            return False
        if not np.isfinite(corrected).all() or not self._valid_quad(
            corrected, self.image_shape
        ):
            return False

        shift = float(np.linalg.norm(corrected - self.corners, axis=1).max())
        if shift > max_shift or shift < min_shift:
            return False

        alpha = 1.0 if shift > 12 else float(np.clip(alpha, 0.0, 1.0))
        blended = (1.0 - alpha) * np.asarray(
            self.corners, dtype=np.float32
        ) + alpha * corrected.astype(np.float32)
        if not self._valid_quad(blended, self.image_shape):
            return False
        self.corners = blended.astype(np.float32)

        # Re-seed features using the corrected quad on the current frame so
        # background points that entered the drifted mask cannot pull the pose.
        if self.prev_gray is not None:
            refreshed = self._detect_points(self.prev_gray, self.corners)
            if refreshed is not None:
                self.points = refreshed
        return True

    def is_stable(self) -> bool:
        return self.stable_count >= self.stable_frames_required

    def is_blurry(self) -> bool:
        return self.blur_score < self.blur_threshold
