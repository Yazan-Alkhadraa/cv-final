
"""T4/T5: Detection, reading, searching and occlusion integration."""

from ..contracts import Scene, TrackState
from ..occlusion import detect_occluded_cells


class TrackingController:
    def __init__(self, detector, reader, searcher, words):
        self.detector = detector
        self.reader = reader
        self.searcher = searcher
        self.words = words
        self.reset()

    def reset(self):
        self.matches = ()
        self.version = 0

    def step(self, frame):
        det = self.detector.detect(frame.image)

        if det is None:
            return Scene(TrackState.SEARCH)

        if not self.matches:
            matrix = self.reader.read(
                det.warped, det.rows, det.cols
            )
            self.matches = tuple(
                self.searcher.search(matrix, self.words)
            )
            self.version += 1

        occluded = detect_occluded_cells(
            frame.image,
            det.H,
            det.rows,
            det.cols,
        )

        return Scene(
            TrackState.TRACK,
            det.H_inv,
            det.rows,
            det.cols,
            self.matches,
            occluded=occluded,
            result_version=self.version,
        )
