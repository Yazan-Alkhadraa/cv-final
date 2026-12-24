
import cv2
import numpy as np

from ..contracts import CELL


class PaperDetector:

    def __init__(
        self,
        cell_threshold=0.20,
        change_threshold=0.50,
        confirmation_frames=3
    ):
        self.cell_threshold = cell_threshold
        self.change_threshold = change_threshold
        self.confirmation_frames = confirmation_frames

        self.reset()

    def reset(self):
        self.reference = None
        self.rows = 0
        self.cols = 0
        self.change_count = 0
        self.last_change_ratio = 0.0

    def normalize(self, cell):
        cell = cv2.resize(
            cell,
            (32, 32),
            interpolation=cv2.INTER_AREA
        )

        cell = cv2.GaussianBlur(cell, (3, 3), 0)
        cell = cell.astype(np.float32)

        mean = cell.mean()
        std = cell.std()

        return (cell - mean) / max(std, 1.0)

    def extract_cells(self, warped, rows, cols):

        if warped.ndim == 3:
            warped = cv2.cvtColor(
                warped,
                cv2.COLOR_BGR2GRAY
            )

        cells = []

        for row in range(rows):
            line = []

            for col in range(cols):
                y = row * CELL
                x = col * CELL

                cell = warped[
                    y + 5:y + CELL - 5,
                    x + 5:x + CELL - 5
                ]

                line.append(self.normalize(cell))

            cells.append(line)

        return cells

    def cell_difference(self, reference_cell, current_cell):

        margin = 2

        reference_center = reference_cell[
            margin:32 - margin,
            margin:32 - margin
        ]

        best_difference = float("inf")

        for dy in range(-2, 3):
            for dx in range(-2, 3):

                current_center = current_cell[
                    margin + dy:32 - margin + dy,
                    margin + dx:32 - margin + dx
                ]

                difference = float(
                    np.mean(
                        np.abs(
                            reference_center - current_center
                        )
                    )
                )

                best_difference = min(
                    best_difference,
                    difference
                )

        return best_difference

    def set_reference(self, warped, rows, cols):

        self.rows = rows
        self.cols = cols

        self.reference = self.extract_cells(
            warped,
            rows,
            cols
        )

        self.change_count = 0
        self.last_change_ratio = 0.0

    def detect(
        self,
        warped,
        occluded=None,
        stable=True,
        blurry=False
    ):

        if self.reference is None:
            return False

        if not stable or blurry:
            self.change_count = 0
            return False

        expected_shape = (
            self.rows * CELL,
            self.cols * CELL
        )

        if warped.shape[:2] != expected_shape:
            self.change_count = 0
            return False

        current = self.extract_cells(
            warped,
            self.rows,
            self.cols
        )

        changed = 0
        visible = 0

        for row in range(self.rows):
            for col in range(self.cols):

                if (
                    occluded is not None
                    and occluded[row, col]
                ):
                    continue

                visible += 1

                reference_cell = self.reference[row][col]
                current_cell = current[row][col]

                difference = self.cell_difference(
                    reference_cell,
                    current_cell
                )

                if difference > self.cell_threshold:
                    changed += 1

        total = self.rows * self.cols

        if visible < total * 0.75:
            self.change_count = 0
            self.last_change_ratio = 0.0
            return False

        self.last_change_ratio = (
            changed / max(visible, 1)
        )

        if self.last_change_ratio >= self.change_threshold:
            self.change_count += 1
        else:
            self.change_count = 0

        return (
            self.change_count >= self.confirmation_frames
        )
