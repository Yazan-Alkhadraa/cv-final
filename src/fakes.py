"""FROZEN test doubles driven by a synthetic ground-truth JSON, so nobody waits for anybody."""
import json
import cv2
import numpy as np
from .contracts import CELL, CellReading, GridDetection, MatchStatus, WordMatch


def load_truth(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class FakeDetector:
    def __init__(self, truth):
        self.truth = truth

    def detect(self, bgr, hint_corners=None):
        rows, cols = self.truth["rows"], self.truth["cols"]
        corners = np.float32(self.truth["corners"])
        w, h = cols * CELL, rows * CELL
        H = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        warped = cv2.warpPerspective(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), H, (w, h))
        return GridDetection(corners, rows, cols, H, np.linalg.inv(H), warped, 1.0)


class FakeReader:
    """Valid for upright warps only."""
    def __init__(self, truth):
        self.truth = truth

    def read(self, warped, rows, cols):
        return [[CellReading(ch, 1.0, ((ch, 1.0),)) for ch in line] for line in self.truth["letters"]]


class FakeSearcher:
    def __init__(self, truth):
        self.truth = truth

    def search(self, matrix, words):
        placed = self.truth["placed"]
        return [WordMatch(w, MatchStatus.FOUND, tuple(map(tuple, placed[w]))) if w in placed
                else WordMatch(w, MatchStatus.NOT_FOUND) for w in words]
