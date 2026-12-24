
import cv2
import numpy as np

from ..contracts import CELL


class OcclusionDetector:

    def __init__(self, threshold=0.45):

        self.threshold = threshold
        self.reset()

    def reset(self):

        self.reference = None
        self.rows = 0
        self.cols = 0

    def normalize(self, image):

        if image.ndim == 3:
            image = cv2.cvtColor(
                image, cv2.COLOR_BGR2GRAY
            )

        image = image.astype(np.float32)

        mean = image.mean()
        std = image.std()

        return (image - mean) / max(std, 1.0)

    def set_reference(self, warped, rows, cols):

        self.reference = self.normalize(warped)

        self.rows = rows
        self.cols = cols

    def detect(self, warped):

        mask = np.zeros(
            (self.rows, self.cols),
            dtype=bool
        )

        if self.reference is None:
            return mask

        current = self.normalize(warped)

        if current.shape != self.reference.shape:
            return mask

        for row in range(self.rows):

            for col in range(self.cols):

                y = row * CELL
                x = col * CELL

                ref = self.reference[
                    y + 5:y + CELL - 5,
                    x + 5:x + CELL - 5
                ]

                cur = current[
                    y + 5:y + CELL - 5,
                    x + 5:x + CELL - 5
                ]

                difference = np.mean(
                    np.abs(ref - cur)
                )

                texture_ratio = (
                    cur.std() /
                    max(ref.std(), 0.01)
                )

                if (
                    difference > self.threshold
                    and texture_ratio < 0.5
                ):

                    mask[row, col] = True

        return mask
