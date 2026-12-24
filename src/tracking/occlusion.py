"""Cell-level occlusion detector based on changes inside a perspective-warped grid."""
from __future__ import annotations

import cv2
import numpy as np

from ..contracts import CELL


class OcclusionDetector:
    def __init__(self, threshold: float = 0.45):
        self.threshold = float(threshold)
        self.reset()

    def reset(self) -> None:
        self.reference = None
        self.rows = 0
        self.cols = 0

    @staticmethod
    def normalize(image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = image.astype(np.float32)
        mean = float(image.mean())
        std = float(image.std())
        return (image - mean) / max(std, 1.0)

    def set_reference(self, warped: np.ndarray, rows: int, cols: int) -> None:
        expected = (rows * CELL, cols * CELL)
        if warped.shape[:2] != expected:
            raise ValueError(f"warped shape {warped.shape[:2]} != expected {expected}")
        self.reference = self.normalize(warped)
        self.rows, self.cols = int(rows), int(cols)

    def detect(self, warped: np.ndarray) -> np.ndarray:
        mask = np.zeros((self.rows, self.cols), dtype=bool)
        if self.reference is None:
            return mask
        current = self.normalize(warped)
        if current.shape != self.reference.shape:
            return mask

        for row in range(self.rows):
            for col in range(self.cols):
                y, x = row * CELL, col * CELL
                ref = self.reference[y + 5:y + CELL - 5, x + 5:x + CELL - 5]
                cur = current[y + 5:y + CELL - 5, x + 5:x + CELL - 5]
                if ref.size == 0 or cur.size == 0:
                    continue
                difference = float(np.mean(np.abs(ref - cur)))
                texture_ratio = float(cur.std() / max(float(ref.std()), 0.01))
                if difference > self.threshold and texture_ratio < 0.5:
                    mask[row, col] = True
        return mask
