
"""B2: Bent-path rendering and alternative path selection."""

from dataclasses import replace

import cv2
import numpy as np

from ..contracts import CELL, MatchStatus
from .renderer import AROverlayRenderer


class FreePathRenderer(AROverlayRenderer):
    def __init__(self):
        super().__init__()
        self._signature = None
        self._groups = {}
        self._selected = ()
        self._indices = {}

    def reset(self):
        super().reset()
        self._signature = None
        self._groups = {}
        self._selected = ()
        self._indices = {}

    @staticmethod
    def _path_key(match):
        return tuple(tuple(cell) for cell in match.cells)

    def _select_matches(self):
        self._selected = tuple(
            matches[self._indices[word]]
            for word, matches in self._groups.items()
        )

    def render(self, bgr, scene, fps):
        # Ignore match ordering and result-version changes
        # when the actual paths remain identical.
        groups = {}

        for match in scene.matches:
            groups.setdefault(match.word, []).append(match)

        for word in groups:
            groups[word].sort(
                key=lambda match: self._path_key(match)
            )

        signature = (
            scene.rows,
            scene.cols,
            tuple(
                (
                    word,
                    tuple(
                        self._path_key(match)
                        for match in matches
                    ),
                )
                for word, matches in sorted(groups.items())
            ),
        )

        if signature != self._signature:
            previous_paths = {}

            for word, matches in self._groups.items():
                index = self._indices.get(word, 0)

                if matches and index < len(matches):
                    previous_paths[word] = self._path_key(
                        matches[index]
                    )

            self._groups = groups
            self._indices = {}

            for word, matches in groups.items():
                previous = previous_paths.get(word)
                selected_index = 0

                if previous is not None:
                    for index, match in enumerate(matches):
                        if self._path_key(match) == previous:
                            selected_index = index
                            break

                self._indices[word] = selected_index

            self._signature = signature
        else:
            # Refresh match objects and their statuses.
            self._groups = groups

        self._select_matches()

        selected_scene = replace(
            scene,
            matches=self._selected,
        )

        return super().render(
            bgr,
            selected_scene,
            fps,
        )

    def next_path(self):
        changed = False

        for word, matches in self._groups.items():
            if len(matches) <= 1:
                continue

            self._indices[word] = (
                self._indices[word] + 1
            ) % len(matches)

            changed = True

        if changed:
            self._select_matches()
            self.cached_overlay = None
            self.cache_key = None

        return changed

    def _build_overlay(self, scene):
        width = scene.cols * CELL
        height = scene.rows * CELL

        overlay = np.zeros(
            (height, width, 4),
            dtype=np.uint8,
        )

        for index, match in enumerate(scene.matches):
            if match.status not in (
                MatchStatus.FOUND,
                MatchStatus.DOUBT,
            ):
                continue

            if not match.cells:
                continue

            if any(
                not (
                    0 <= row < scene.rows
                    and 0 <= col < scene.cols
                )
                for row, col in match.cells
            ):
                continue

            color = self.COLORS[
                index % len(self.COLORS)
            ]

            points = np.array(
                [
                    (
                        int((col + 0.5) * CELL),
                        int((row + 0.5) * CELL),
                    )
                    for row, col in match.cells
                ],
                dtype=np.int32,
            )

            if len(points) >= 2:
                cv2.polylines(
                    overlay,
                    [points],
                    False,
                    (*color, 190),
                    self.line_width,
                    cv2.LINE_AA,
                )

            radius = max(2, self.line_width // 2)

            for x, y in points:
                cv2.circle(
                    overlay,
                    (int(x), int(y)),
                    radius,
                    (*color, 190),
                    -1,
                    cv2.LINE_AA,
                )

            labels = [
                (points[0], "1")
            ]

            if len(points) > 1:
                labels.append(
                    (points[-1], str(len(points)))
                )

            for (x, y), label in labels:
                position = (
                    int(x) + 12,
                    int(y) - 12,
                )

                cv2.putText(
                    overlay,
                    label,
                    position,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 0, 255),
                    3,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    overlay,
                    label,
                    position,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        return overlay

    def _status_layout(self, scene, width):
        labels = []

        for match in scene.matches:
            count = len(
                self._groups.get(match.word, [])
            )

            index = self._indices.get(
                match.word, 0
            )

            if count > 1:
                match = replace(
                    match,
                    word=(
                        f"{match.word} "
                        f"[{index + 1}/{count}]"
                    ),
                )

            labels.append(match)

        labelled_scene = replace(
            scene,
            matches=tuple(labels),
        )

        return super()._status_layout(
            labelled_scene,
            width,
        )
