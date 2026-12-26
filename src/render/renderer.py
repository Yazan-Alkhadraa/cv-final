
"""T5 (Student E). AR projection, word overlays and status bar."""

import cv2
import numpy as np

from ..contracts import CELL, MatchStatus
from ..occlusion import skin_mask_of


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
        (0, 0, 255),
        (0, 128, 128),
    ]

    def __init__(self, smoothing=0.25, line_width=22):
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

            color = self.COLORS[index % len(self.COLORS)]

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
            # strong smoothing only for jitter; follow real motion immediately (no lag)
            motion = float(np.linalg.norm(current_corners - self.smoothed_corners, axis=1).max())
            alpha = min(1.0, max(self.smoothing, (motion - 1.0) / 4.0))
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

    def _status_layout(self, scene, width):
        """Lay out the status panel below the camera frame (own strip, no overlap)."""
        placements = []
        x, y = 12, 54
        bottom = y + 12
        for index, match in enumerate(scene.matches):
            if match.status == MatchStatus.FOUND:
                color = self.COLORS[index % len(self.COLORS)]
                label = match.word
            elif match.status == MatchStatus.DOUBT:
                color = self.COLORS[index % len(self.COLORS)]
                label = match.word + "?"
            else:
                color = (150, 150, 150)
                label = match.word + " X"
            text_width = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2
            )[0][0]
            if x > 12 and x + text_width > width - 12:
                x = 12
                y += 19
                bottom = y + 12
            placements.append((label, color, x, y))
            x += text_width + 20
        return max(66, bottom), placements

    def _draw_status(self, panel, scene, fps):
        panel[:] = (25, 25, 25)
        width = panel.shape[1]
        _height, placements = self._status_layout(scene, width)

        state_text = (
            f"{scene.state.name}  "
            f"{scene.rows}x{scene.cols}  "
            f"FPS {fps:.1f}"
        )
        cv2.putText(
            panel,
            state_text,
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        for label, color, x, y in placements:
            cv2.putText(
                panel,
                label,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2,
                cv2.LINE_AA,
            )
        return panel

    def render(self, bgr, scene, fps):
        output = bgr.copy()
        if scene.H_inv is None:
            self.smoothed_corners = None  # sheet lost: do not glide from the old pose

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

            # blend only where lines exist
            x, y, w, h = cv2.boundingRect(warped[:, :, 3])
            if w and h:
                roi = output[y:y + h, x:x + w]
                a = warped[y:y + h, x:x + w, 3].astype(np.uint16)
                a = a[:, :, None]
                roi[:] = ((roi * (255 - a) + warped[y:y + h, x:x + w, :3] * a) // 255)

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

        if scene.H_inv is not None:
            # nothing (lines or outline) is ever painted over the hand
            hand = cv2.dilate(skin_mask_of(bgr), np.ones((7, 7), np.uint8)) > 0
            output[hand] = bgr[hand]

        status_height, _ = self._status_layout(scene, output.shape[1])
        panel = np.empty((status_height, output.shape[1], 3), dtype=np.uint8)
        self._draw_status(panel, scene, fps)
        # Give the status/word data its own strip below the camera frame so it
        # never covers camera pixels or the HUD.
        return np.vstack((output, panel))
