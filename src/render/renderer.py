
"""T5 (Student E). AR projection, word overlays and status bar."""

import cv2
import numpy as np

from ..contracts import CELL, MatchStatus


class AROverlayRenderer:
    COLORS = [
        (0, 220, 0),
        (255, 120, 0),
        (0, 180, 255),
        (255, 0, 220),
        (220, 220, 0),
        (180, 80, 255),
        (0, 255, 255),
        (255, 180, 100),
    ]

    def __init__(self, smoothing=0.25, line_width=12):
        self.smoothing = smoothing
        self.line_width = line_width
        self.cached_overlay = None
        self.cache_key = None
        self.smoothed_corners = None

    def reset(self):
        self.cached_overlay = None
        self.cache_key = None
        self.smoothed_corners = None

    def _make_cache_key(self, scene):
        return (
            scene.result_version,
            scene.rows,
            scene.cols,
            tuple(
                (m.word, m.status, tuple(m.cells))
                for m in scene.matches
            ),
        )

    def _build_overlay(self, scene):
        width = scene.cols * CELL
        height = scene.rows * CELL

        overlay = np.zeros((height, width, 4), dtype=np.uint8)

        for index, match in enumerate(scene.matches):
            if match.status not in (MatchStatus.FOUND, MatchStatus.DOUBT):
                continue

            if not match.cells:
                continue

            color = (
                (0, 165, 255)
                if match.status == MatchStatus.DOUBT
                else self.COLORS[index % len(self.COLORS)]
            )

            points = []

            for row, col in match.cells:
                if not (0 <= row < scene.rows and 0 <= col < scene.cols):
                    continue

                x = int((col + 0.5) * CELL)
                y = int((row + 0.5) * CELL)
                points.append((x, y))

            if not points:
                continue

            if len(points) >= 2:
                cv2.line(
                    overlay,
                    points[0],
                    points[-1],
                    (*color, 190),
                    self.line_width,
                    cv2.LINE_AA,
                )

            radius = self.line_width // 2

            for point in (points[0], points[-1]):
                cv2.circle(
                    overlay,
                    point,
                    radius,
                    (*color, 190),
                    -1,
                    cv2.LINE_AA,
                )

        return overlay

    def _get_overlay(self, scene):
        key = self._make_cache_key(scene)

        if self.cached_overlay is None or key != self.cache_key:
            self.cached_overlay = self._build_overlay(scene)
            self.cache_key = key

        return self.cached_overlay

    def _smooth_homography(self, H_inv, rows, cols):
        width = cols * CELL
        height = rows * CELL

        grid_corners = np.float32([
            [0, 0],
            [width, 0],
            [width, height],
            [0, height],
        ])

        current_corners = cv2.perspectiveTransform(
            grid_corners.reshape(-1, 1, 2),
            H_inv,
        ).reshape(4, 2)

        if self.smoothed_corners is None:
            self.smoothed_corners = current_corners.copy()
        else:
            alpha = self.smoothing
            self.smoothed_corners = (
                alpha * current_corners
                + (1.0 - alpha) * self.smoothed_corners
            )

        return cv2.getPerspectiveTransform(
            grid_corners,
            self.smoothed_corners.astype(np.float32),
        )

    def _apply_occlusion(self, overlay, occluded):
        if occluded is None:
            return overlay

        result = overlay.copy()

        rows, cols = occluded.shape

        for row in range(rows):
            for col in range(cols):
                if occluded[row, col]:
                    y1 = row * CELL
                    y2 = (row + 1) * CELL
                    x1 = col * CELL
                    x2 = (col + 1) * CELL

                    result[y1:y2, x1:x2, 3] = 0

        return result

    def _draw_status(self, image, scene, fps):
        height, width = image.shape[:2]

        bar_height = 72
        y1 = max(0, height - bar_height)

        cv2.rectangle(
            image,
            (0, y1),
            (width, height),
            (25, 25, 25),
            -1,
        )

        state_text = (
            f"{scene.state.name}  "
            f"{scene.rows}x{scene.cols}  "
            f"FPS {fps:.1f}"
        )

        cv2.putText(
            image,
            state_text,
            (12, y1 + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        x = 12
        y = y1 + 54

        for index, match in enumerate(scene.matches):
            if match.status == MatchStatus.FOUND:
                color = self.COLORS[index % len(self.COLORS)]
                label = match.word

            elif match.status == MatchStatus.DOUBT:
                color = (0, 165, 255)
                label = match.word + "?"

            else:
                color = (150, 150, 150)
                label = match.word + " X"

            cv2.putText(
                image,
                label,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2,
                cv2.LINE_AA,
            )

            x += cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                2,
            )[0][0] + 20

            if x > width - 120:
                x = 12
                y += 19

        return image

    def render(self, bgr, scene, fps):
        output = bgr.copy()

        if (
            scene.H_inv is not None
            and scene.rows > 0
            and scene.cols > 0
        ):
            width = scene.cols * CELL
            height = scene.rows * CELL

            H_smoothed = self._smooth_homography(
                scene.H_inv,
                scene.rows,
                scene.cols,
            )

            overlay = self._get_overlay(scene)
            overlay = self._apply_occlusion(
                overlay,
                scene.occluded,
            )

            warped = cv2.warpPerspective(
                overlay,
                H_smoothed,
                (output.shape[1], output.shape[0]),
                flags=cv2.INTER_LINEAR,
            )

            alpha = warped[:, :, 3:4].astype(np.float32) / 255.0

            output = (
                output.astype(np.float32) * (1.0 - alpha)
                + warped[:, :, :3].astype(np.float32) * alpha
            ).clip(0, 255).astype(np.uint8)

            grid_corners = np.float32([
                [0, 0],
                [width, 0],
                [width, height],
                [0, height],
            ]).reshape(-1, 1, 2)

            image_corners = cv2.perspectiveTransform(
                grid_corners,
                H_smoothed,
            )

            cv2.polylines(
                output,
                [np.int32(image_corners)],
                True,
                (0, 200, 0),
                2,
                cv2.LINE_AA,
            )

        return self._draw_status(output, scene, fps)
