
import cv2
import numpy as np


class OpticalTracker:

    def __init__(self):

        self.min_points = 10
        self.max_points = 250
        self.refresh_points = 60
        self.max_error = 3.0

        self.lk_params = dict(
            winSize=(31, 31),
            maxLevel=4,
            criteria=(
                cv2.TERM_CRITERIA_EPS |
                cv2.TERM_CRITERIA_COUNT,
                40,
                0.01
            )
        )

        self.reset()

    def reset(self):

        self.old_gray = None
        self.points = None
        self.corners = None

        self.inliers = 0
        self.error = None
        self.motion = 0.0
        self.blur = 0.0
        self.direction_balance = 0.0

    def gray(self, image):

        if image.ndim == 2:
            return image

        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    def valid_polygon(self, corners):

        if corners is None:
            return False

        polygon = np.asarray(
            corners,
            dtype=np.float32
        ).reshape(4, 2)

        if not np.isfinite(polygon).all():
            return False

        return (
            cv2.isContourConvex(polygon)
            and cv2.contourArea(polygon) > 1000
        )

    def detect_points(self, gray, corners):

        mask = np.zeros(
            gray.shape,
            dtype=np.uint8
        )

        cv2.fillConvexPoly(
            mask,
            corners.reshape(4, 2).astype(np.int32),
            255
        )

        return cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_points,
            qualityLevel=0.005,
            minDistance=5,
            mask=mask
        )

    def calculate_blur(self, gray, corners):

        mask = np.zeros(gray.shape, np.uint8)

        cv2.fillConvexPoly(
            mask,
            corners.reshape(4, 2).astype(np.int32),
            255
        )

        mask = cv2.erode(
            mask,
            np.ones((9, 9), np.uint8)
        )

        roi = mask > 0

        if not roi.any():
            self.direction_balance = 0.0
            return 0.0

        # Suppress impulse noise.
        median = cv2.medianBlur(gray, 3)

        # Suppress high-frequency random noise.
        filtered = cv2.GaussianBlur(
            median, (5, 5), 1.2
        )

        # Measure overall image sharpness.
        lap = cv2.Laplacian(
            filtered, cv2.CV_32F
        )

        # Measure directional edge energy.
        gx = cv2.Sobel(
            filtered, cv2.CV_32F, 1, 0, ksize=3
        )

        gy = cv2.Sobel(
            filtered, cv2.CV_32F, 0, 1, ksize=3
        )

        ex = float(np.mean(gx[roi] ** 2))
        ey = float(np.mean(gy[roi] ** 2))

        self.direction_balance = (
            min(ex, ey) / max(ex, ey, 1e-6)
        )

        return float(lap[roi].var())

    def initialize(self, image, corners):

        self.reset()

        gray = self.gray(image)

        corners = np.asarray(
            corners,
            dtype=np.float32
        ).reshape(4, 2)

        if not self.valid_polygon(corners):
            return False

        points = self.detect_points(
            gray,
            corners
        )

        if points is None:
            return False

        if len(points) < self.min_points:
            return False

        self.old_gray = gray.copy()
        self.points = points
        self.corners = corners.copy()

        self.inliers = len(points)

        self.blur = self.calculate_blur(
            gray,
            corners
        )

        return True

    def update(self, image):

        if self.points is None:
            return False

        if len(self.points) < self.min_points:
            return False

        gray = self.gray(image)

        if gray.shape != self.old_gray.shape:
            self.reset()
            return False

        next_points, status, _ = (
            cv2.calcOpticalFlowPyrLK(
                self.old_gray,
                gray,
                self.points,
                None,
                **self.lk_params
            )
        )

        if next_points is None or status is None:
            return False

        good = (
            status.ravel().astype(bool)
            & np.isfinite(next_points).all(axis=(1, 2))
        )

        old = self.points[good]
        new = next_points[good]

        if len(old) < self.min_points:
            return False

        back_points, back_status, _ = (
            cv2.calcOpticalFlowPyrLK(
                gray,
                self.old_gray,
                new,
                None,
                **self.lk_params
            )
        )

        if back_points is None or back_status is None:
            return False

        fb_error = np.linalg.norm(
            old.reshape(-1, 2)
            - back_points.reshape(-1, 2),
            axis=1
        )

        good = (
            back_status.ravel().astype(bool)
            & (fb_error < 1.5)
        )

        old = old[good]
        new = new[good]

        if len(old) < self.min_points:
            return False

        H, mask = cv2.findHomography(
            old,
            new,
            cv2.RANSAC,
            3.0
        )

        if H is None or mask is None:
            return False

        if not np.isfinite(H).all():
            return False

        good = mask.ravel().astype(bool)

        self.inliers = int(good.sum())

        if self.inliers < self.min_points:
            return False

        if self.inliers / len(old) < 0.5:
            return False

        projected = cv2.perspectiveTransform(
            old[good],
            H
        )

        self.error = float(
            np.mean(
                np.linalg.norm(
                    projected.reshape(-1, 2)
                    - new[good].reshape(-1, 2),
                    axis=1
                )
            )
        )

        if self.error > self.max_error:
            return False

        new_corners = cv2.perspectiveTransform(
            self.corners.reshape(-1, 1, 2),
            H
        ).reshape(4, 2)

        if not self.valid_polygon(new_corners):
            return False

        self.motion = float(
            np.mean(
                np.linalg.norm(
                    new_corners - self.corners,
                    axis=1
                )
            )
        )

        self.corners = new_corners

        self.blur = self.calculate_blur(
            gray,
            self.corners
        )

        self.points = new[good].reshape(
            -1, 1, 2
        ).astype(np.float32)

        if len(self.points) < self.refresh_points:

            fresh = self.detect_points(
                gray,
                self.corners
            )

            if fresh is not None:

                if len(fresh) > len(self.points):
                    self.points = fresh

        self.old_gray = gray.copy()

        return True

    def is_stable(self):

        return self.motion < 2.0

    def is_blurry(self):

        return (
            self.blur < 40.0
            or self.direction_balance < 0.35
        )
