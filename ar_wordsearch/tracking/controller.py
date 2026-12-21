"""T4 (Student D). Baseline: full detection on every frame, no tracking. Replace the body, keep the API."""
from ..contracts import Scene, TrackState


class TrackingController:
    def __init__(self, detector, reader, searcher, words):
        self.detector, self.reader, self.searcher, self.words = detector, reader, searcher, words
        self.reset()

    def reset(self):
        self.matches, self.version = (), 0

    def step(self, frame):
        det = self.detector.detect(frame.image)
        if det is None:
            return Scene(TrackState.SEARCH)
        if not self.matches:
            matrix = self.reader.read(det.warped, det.rows, det.cols)
            self.matches = tuple(self.searcher.search(matrix, self.words))
            self.version += 1
        return Scene(TrackState.TRACK, det.H_inv, det.rows, det.cols, self.matches,
                     result_version=self.version)
