"""T4/T5: Detection, reading (4 rotations), searching and occlusion integration."""

from dataclasses import replace

import cv2
import cv2
import numpy as np

from ..contracts import CELL, MatchStatus, Scene, TrackState, warped_to_cell_maps
from ..occlusion import detect_occluded_cells
from .alignment import cell_similarity, follow, reorient


class TrackingController:
    def __init__(self, detector, reader, searcher, words):
        self.detector = detector
        self.reader = reader
        self.searcher = searcher
        self.words = words
        self.reset()

    MAX_FOLLOW = 90   # frames without any detection before giving up
    DETECT_EVERY = 8  # full detection is slow; optical flow covers the frames between
    NEW_SHEET = 3     # consecutive different detections before reading again

    def reset(self):
        self.matches = ()
        self.version = 0
        self.ref = None          # warped grid that fixes the orientation
        self.H = self.gray = None
        self.lost = self.different = self.age = self.since = 0

    def _read_and_search(self, det):
        # FakeReader has no rotation support
        if not hasattr(self.reader, "_read_rotations"):
            matrix = self.reader.read(det.warped, det.rows, det.cols)
            self.reference = det.warped.copy()
            return tuple(self.searcher.search(matrix, self.words))

        _, rotated, _, matches = self.reader._read_rotations(
            det.warped, det.rows, det.cols, self.searcher, self.words
        )
        self.reference = rotated.copy()
        return tuple(matches)

    def _orientation(self, warped):
        """Which rot90 of the current warp looks like the saved upright grid."""
        small = lambda img: cv2.resize(img, (160, 160), interpolation=cv2.INTER_AREA)
        ref = small(self.reference)
        scores = {}
        for k in range(4):
            rotated = np.rot90(warped, k)
            if rotated.shape == self.reference.shape:
                scores[k] = float(cv2.matchTemplate(small(rotated), ref, cv2.TM_CCOEFF_NORMED)[0, 0])
        if not scores:
            return self.k
        best = max(scores, key=scores.get)
        # keep the current angle unless another one is clearly better
        if self.k in scores and scores[best] - scores[self.k] < 0.05:
            return self.k
        return best

    def _read(self, det):
        self.matches = self._read_and_search(det)
        self.ref, self.age = det.warped.copy(), 0
        self.version += 1

    def _follow(self, image, gray):
        if self.H is None or self.ref is None:
            return None
        rows, cols = self.ref.shape[0] // CELL, self.ref.shape[1] // CELL
        return follow(self.gray, image, gray, self.H, rows, cols)

    def step(self, frame):
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        tracked = self._follow(frame.image, gray) if self.lost <= self.MAX_FOLLOW else None

        self.since += 1
        self.age += 1
        nothing_found = all(m.status == MatchStatus.NOT_FOUND for m in self.matches)
        reread = nothing_found and self.age >= 30

        H = tracked
        if tracked is None or self.since >= self.DETECT_EVERY or reread:
            self.since = 0
            det = self.detector.detect(frame.image)
            aligned = None
            if det is not None and self.ref is not None:
                rows, cols = self.ref.shape[0] // CELL, self.ref.shape[1] // CELL
                aligned = reorient(det, self.ref, rows, cols)
                self.different = 0 if aligned else self.different + 1
                if self.different >= self.NEW_SHEET:
                    self.ref, self.different = None, 0
                    H = None
            if det is not None and (self.ref is None or reread):
                self._read(det)
                aligned = det
            if aligned is not None:
                H, self.lost = aligned.H, 0
            else:
                self.lost += self.DETECT_EVERY if tracked is not None else 1

        self.H, self.gray = H, gray
        if H is None:
            return Scene(TrackState.SEARCH)

        rows, cols = self.ref.shape[0] // CELL, self.ref.shape[1] // CELL
        occluded = detect_occluded_cells(frame.image, H, rows, cols)
        # any other object (pen, sleeve): cells that no longer look like they did
        warped = cv2.warpPerspective(gray, H, (cols * CELL, rows * CELL))
        changed = cell_similarity(warped, self.ref, rows, cols) < 0.3
        if changed.mean() <= 0.4:  # more than that is blur, not an object
            occluded |= changed

        return Scene(
            TrackState.TRACK,
            np.linalg.inv(H),
            rows,
            cols,
            self.matches,
            occluded=occluded,
            result_version=self.version,
        )
